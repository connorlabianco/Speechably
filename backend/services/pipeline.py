"""
End-to-end analysis of one upload.

    upload -> ffmpeg (16 kHz WAV + small MP3)
           -> VAD (speech, pauses, noise floor)
           -> transcription (verbatim, timestamped utterances)          [audio]
                Gemini if the user gave a key, else local faster-whisper
           -> utterances snapped to real pauses, merged/windowed
           -> per utterance, in parallel channels:
                voice: WavLM arousal/dominance/valence + prosody        [audio only]
                words: text-only VAD ratings                            [text only]
                       local text model (WORDS_RATER=local or TEXT_AFFECT_MODEL set),
                       else Gemini with a key, else skipped (single channel)
           -> fusion: calibration, reliability, p_incon, conflict typing
           -> coaching feedback on the fused timeline: Gemini with a key,
              else deterministic rules (services/feedback_rules.py)

With no API key the whole analysis runs locally ("keyless mode").

The output keeps the keys the existing frontend reads (emotion_segments,
transcription_data, emotion_metrics, speech_clarity, wps_data,
gemini_analysis) and adds `affect`, which holds the full voice/words/
perceived breakdown.
"""
import os
import re
import statistics
from typing import Callable, Dict, Optional

from services.acoustic_model import get_acoustic_model
from services.audio_service import AudioService, load_wav
from services import feedback_rules
from services.fusion import FusionConfig, fuse_utterances, summarize
from services.gemini_service import GeminiService, GeminiError
from services.prosody import utterance_prosody
from services.segmentation import build_utterances, detect_speech
from services.text_affect import get_text_affect_model
from services.transcribe_local import get_local_transcriber

FUSION_DESCRIPTION = "residual model: voice vs. what these words predict (fusion.py)"
FUSION_DESCRIPTION_V1 = "reliability-gated VAD comparison, p_incon via 2-component GMM"
KEY_ERRORS = ("invalid_key", "missing_key", "quota")

FILLERS = re.compile(r"\b(um+|uh+|er+|erm|hmm+|like|you know|sort of|kind of|i mean)\b", re.I)


def _fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def _rate_words(texts, gemini, warnings):
    """Pick the words rater. Returns (ratings | None, label).

    WORDS_RATER=local, or unset with a configured TEXT_AFFECT_MODEL -> local text model
    (falls back to Gemini if it fails and a key exists); otherwise Gemini with a key;
    otherwise None (single-channel analysis).
    """
    n_warn = len(warnings)
    pref = (os.environ.get("WORDS_RATER") or "").strip().lower()
    local = get_text_affect_model()
    use_local = pref == "local" or (not pref and local.configured)
    if use_local:
        try:
            return local.rate(texts), f"local ({local.model_id})"
        except Exception as e:  # noqa: BLE001 - weights missing, torch not installed, ...
            warnings.append(f"Local text model failed ({type(e).__name__}: {e}); "
                            + ("used Gemini for the words instead." if gemini
                               else "the words could not be rated, so conflicts were not checked."))
    if gemini:
        try:
            return gemini.rate_text_affect(texts), "gemini (text only)"
        except GeminiError as e:
            if e.code in ("invalid_key", "quota"):
                raise
            warnings.append(f"Text rating failed ({e}); conflicts could not be checked.")
    if len(warnings) == n_warn:
        warnings.append("No local text model is configured and no Gemini key was given, so the words were not "
                        "rated and tone-versus-words conflicts were not checked.")
    return None, "none"


def analyze_upload(path: str, work_dir: str, api_key: Optional[str],
                   progress: Optional[Callable[[str, float], None]] = None,
                   max_seconds: float = 900.0,
                   fusion_cfg: Optional[FusionConfig] = None) -> Dict:
    def step(msg, frac):
        if progress:
            progress(msg, frac)

    gemini = GeminiService(api_key) if api_key else None   # None: keyless mode
    step("Extracting audio", 0.05)
    audio_info = AudioService().extract(path, work_dir)
    if audio_info.duration > max_seconds:
        raise GeminiError(f"Recordings are limited to {int(max_seconds // 60)} minutes "
                          f"(this one is {audio_info.duration / 60:.1f}).", 400, "too_long")
    audio = load_wav(audio_info.wav_path)
    vad = detect_speech(audio)
    if not vad.speech.any():
        raise GeminiError("No speech was detected in this recording.", 400, "no_speech")

    warnings = []
    raw_utts, transcription_used = [], "none"
    if gemini:
        step("Transcribing with Gemini", 0.15)
        try:
            with open(audio_info.mp3_path, "rb") as f:
                raw_utts = gemini.transcribe(f.read(), audio_info.duration)["utterances"]
            transcription_used = "gemini"
        except GeminiError as e:
            if e.code in KEY_ERRORS:
                raise
            warnings.append(f"Gemini transcription failed ({e}); used local Whisper instead.")
    if transcription_used == "none":
        step("Transcribing locally (Whisper)", 0.15)
        try:
            local = get_local_transcriber()
            raw_utts = local.transcribe(audio, audio_info.duration)["utterances"]
            transcription_used = f"whisper ({local.model_name})"
        except Exception as e:  # noqa: BLE001 - model missing, out of memory, bad audio
            warnings.append(f"Transcription failed ({e}); analysed voice only.")
            raw_utts = []

    utts, text_ok = build_utterances(raw_utts, vad, audio_info.duration)
    if not utts:
        raise GeminiError("Could not find any speech segments to analyse.", 400, "no_speech")

    step("Scoring the voice", 0.35)
    model = get_acoustic_model()
    records = []
    for i, u in enumerate(utts):
        voice_raw = model.predict_windows(audio, u.windows or [(u.start, u.end)])
        pros = utterance_prosody(audio, vad, u.start, u.end)
        n_words = u.n_words
        dur = max(u.duration, 1e-3)
        speech_t = max(pros["speech_time"], 1e-3)
        records.append({
            "start": round(u.start, 2), "end": round(u.end, 2), "text": u.text,
            "n_words": n_words,
            "wps": round(n_words / dur, 2),
            "articulation_rate": round(n_words / speech_t, 2),
            "fillers": len(FILLERS.findall(u.text)),
            "voice_raw": {k: round(v, 4) for k, v in voice_raw.items() if k != "category_probs"},
            "voice_categories": voice_raw.get("category_probs"),
            "prosody": pros,
        })
        step("Scoring the voice", 0.35 + 0.35 * (i + 1) / len(utts))

    words_used = "none"
    if text_ok:
        step("Reading the words (text only)", 0.72)
        texts = [r["text"] for r in records]
        ratings, words_used = _rate_words(texts, gemini, warnings)
        if ratings:
            for r, rating in zip(records, ratings):
                r["words"] = rating
        else:
            words_used = "none"

    step("Comparing voice and words", 0.8)
    fused = fuse_utterances(records, fusion_cfg)
    affect_summary = summarize(fused, audio_info.duration)

    # ---- pace / clarity metrics (kept compatible with the old UI)
    wps_vals = [r["wps"] for r in fused if r["n_words"] > 0]
    total_words = sum(r["n_words"] for r in fused)
    speech_total = float(vad.speech.sum()) * 0.010
    long_pauses = [p for p in vad.pauses(1.5)]
    fillers = sum(r["fillers"] for r in fused)
    avg_wps = round(total_words / max(sum(r["end"] - r["start"] for r in fused), 1e-3), 2)
    in_range = (sum((r["end"] - r["start"]) for r in fused if 2.0 <= r["wps"] <= 3.0)
                / max(sum(r["end"] - r["start"] for r in fused if r["n_words"]), 1e-3))
    filler_rate = fillers / max(total_words, 1)
    clarity_score = round(100 * max(0.0, min(1.0, 0.6 * in_range + 0.4 * (1 - min(filler_rate * 10, 1)))), 1)
    speech_clarity = {
        "avg_wps": avg_wps,
        "wps_variation": round(statistics.stdev(wps_vals), 2) if len(wps_vals) > 1 else 0.0,
        "clarity_score": clarity_score,
        "total_words": total_words,
        "filler_count": fillers,
        "filler_rate_per_100_words": round(100 * filler_rate, 1),
        "long_pauses": len(long_pauses),
        "speech_seconds": round(speech_total, 1),
        "pace_in_range_share": round(in_range, 3),
        "clarity_score_method": "60% share of speaking time at 2-3 words/s + 40% low filler rate",
    }

    label_seconds = affect_summary.get("label_seconds", {})
    total_lab = sum(label_seconds.values()) or 1.0
    main = max(label_seconds, key=label_seconds.get) if label_seconds else "unknown"
    transitions = [f"{a['label']} → {b['label']}" for a, b in zip(fused, fused[1:]) if a["label"] != b["label"]]
    emotion_metrics = {
        "emotion_counts": {k: round(v, 1) for k, v in label_seconds.items()},
        "emotion_diversity": len(label_seconds),
        "main_emotion": main,
        "main_emotion_percentage": round(100 * label_seconds.get(main, 0) / total_lab, 1),
        "versatility_score": round(min(len(label_seconds) / 5 * 100, 100), 1),
        "transitions": transitions,
        "basis": "share of speaking time (not segment count)",
    }

    transcription_data = [{
        "start": r["start"], "end": r["end"], "text": r["text"], "wps": r["wps"],
        "emotion": r["label"], "status": r["status"],
        "conflict": r["conflict"]["type"] if r.get("conflict") else None,
    } for r in fused]
    emotion_segments = [{"time_range": f"{_fmt(r['start'])} - {_fmt(r['end'])}", "emotion": r["label"]}
                        for r in fused]
    wps_data = [{"Time": round((r["start"] + r["end"]) / 2, 2), "WPS": r["wps"], "Emotion": r["label"]}
                for r in fused if r["n_words"] > 0]

    step("Writing coaching feedback", 0.88)
    feedback, feedback_used = None, "rules"
    if gemini:
        try:
            feedback = gemini.coaching_feedback(fused, affect_summary, speech_clarity)
            feedback_used = "gemini"
        except GeminiError as e:
            if e.code == "invalid_key":
                raise
            warnings.append(f"Gemini feedback failed ({e}); used rule-based feedback instead.")
    if feedback is None:
        feedback = feedback_rules.coaching_feedback(fused, affect_summary, speech_clarity)

    step("Done", 1.0)
    return {
        "duration": audio_info.duration,
        "emotion_segments": emotion_segments,
        "transcription_data": transcription_data,
        "gemini_analysis": feedback,
        "emotion_metrics": emotion_metrics,
        "speech_clarity": speech_clarity,
        "wps_data": wps_data,
        "affect": {
            "method": {
                "segmentation": "utterances from transcript, snapped to VAD pauses",
                "voice_model": model.model_id,
                "transcription": transcription_used,
                "words_model": words_used,
                "feedback": feedback_used,
                "fusion": FUSION_DESCRIPTION if (fusion_cfg or FusionConfig()).method == "residual"
                else FUSION_DESCRIPTION_V1,
                "keyless": gemini is None,
                "text_available": text_ok,
            },
            "summary": affect_summary,
            # voice_raw is kept so training/calibrate_fusion.py can recalibrate from saved analyses
            "utterances": fused,
            "warnings": warnings,
        },
    }
