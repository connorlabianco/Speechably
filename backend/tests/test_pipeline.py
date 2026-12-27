"""
Tests for segmentation, fusion and the full pipeline. They need only numpy,
pydantic and ffmpeg: torch, transformers and Gemini are replaced with fakes.

    cd backend && python -m pytest -q tests
"""
import os
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import segmentation as seg  # noqa: E402
from services.fusion import FusionConfig, fuse_utterances, p_incongruent, summarize  # noqa: E402

SR = 16000


def tone_track(spec, noise=0.002, seed=0):
    """spec: list of (seconds, amplitude, f0). amplitude 0 -> silence."""
    rng = np.random.default_rng(seed)
    parts = []
    for secs, amp, f0 in spec:
        t = np.arange(int(secs * SR)) / SR
        sig = amp * np.sin(2 * np.pi * f0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)) if amp else 0 * t
        parts.append(sig)
    x = np.concatenate(parts)
    return (x + noise * rng.standard_normal(len(x))).astype(np.float32)


def write_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


# ------------------------------------------------------------ segmentation
def test_vad_finds_speech_and_pauses():
    x = tone_track([(0.5, 0, 0), (3.0, 0.3, 140), (0.8, 0, 0), (2.5, 0.3, 160), (0.5, 0, 0)])
    vad = seg.detect_speech(x)
    regs = vad.regions()
    assert len(regs) == 2, regs
    assert abs(regs[0][0] - 0.5) < 0.1 and abs(regs[0][1] - 3.5) < 0.1
    pauses = vad.pauses()
    assert len(pauses) == 1 and 0.6 < pauses[0][1] - pauses[0][0] < 1.0


def test_vad_finds_no_speech_in_silence_hum_tones_or_white_noise():
    rng = np.random.default_rng(1)
    t = np.arange(3 * SR) / SR
    for x in (np.zeros(3 * SR), 0.03 * rng.standard_normal(3 * SR), 0.05 * np.sin(2 * np.pi * 60 * t),
              np.clip(1.5 * np.sin(2 * np.pi * 220 * t), -1, 1), 0.0005 * rng.standard_normal(3 * SR)):
        assert not seg.detect_speech(x.astype(np.float32)).speech.any()
    # quiet speech-like audio with pauses is still found
    x = tone_track([(0.5, 0, 0), (2.0, 0.01, 140), (0.5, 0, 0)], noise=0.0003)
    assert len(seg.detect_speech(x).regions()) == 1


def test_boundaries_snap_to_pauses_and_merge_short():
    x = tone_track([(0.5, 0, 0), (3.0, 0.3, 140), (0.8, 0, 0), (0.6, 0.3, 150),
                    (0.7, 0, 0), (2.5, 0.3, 160), (0.5, 0, 0)])
    vad = seg.detect_speech(x)
    dur = len(x) / SR
    # Gemini-style timestamps that are off by ~0.4 s
    raw = [{"start": 0.1, "end": 3.9, "text": "first sentence here ok"},
           {"start": 3.9, "end": 4.6, "text": "yeah"},
           {"start": 4.6, "end": 8.6, "text": "third sentence is right here"}]
    utts, ok = seg.build_utterances(raw, vad, dur)
    assert ok
    # 'yeah' (0.6 s of speech) is merged into a neighbour
    assert len(utts) == 2
    assert "yeah" in utts[0].text or "yeah" in utts[1].text
    # boundaries trimmed to real speech, not Gemini's guesses
    assert abs(utts[0].start - 0.5) < 0.15


def test_numeric_order_not_lexicographic():
    """Regression test for the old bug, where segment_10 sorted before segment_2."""
    spec = []
    for i in range(12):
        spec += [(1.6, 0.3, 120 + 5 * i), (0.5, 0, 0)]
    x = tone_track(spec)
    vad = seg.detect_speech(x)
    raw = [{"start": i * 2.1, "end": i * 2.1 + 1.6, "text": f"utterance number {i} here"} for i in range(12)]
    utts, _ = seg.build_utterances(raw, vad, len(x) / SR)
    starts = [u.start for u in utts]
    assert starts == sorted(starts)
    assert [int(u.text.split()[2]) for u in utts] == list(range(12))


def test_long_utterance_gets_pause_aligned_windows():
    x = tone_track([(6.0, 0.3, 140), (0.4, 0, 0), (7.0, 0.3, 150)])
    vad = seg.detect_speech(x)
    utts, _ = seg.build_utterances([{"start": 0, "end": 13.4, "text": "long " * 30}], vad, len(x) / SR)
    w = utts[0].windows
    assert len(w) == 2 and all(e - s <= 10.0 for s, e in w)
    assert 5.9 < w[0][1] < 6.5


def test_vad_fallback_without_transcript():
    x = tone_track([(3.0, 0.3, 140), (1.0, 0, 0), (3.0, 0.3, 150)])
    vad = seg.detect_speech(x)
    utts, ok = seg.build_utterances([], vad, len(x) / SR)
    assert not ok and len(utts) == 2


# ------------------------------------------------------------------ fusion
CFG = FusionConfig()


def raw_for(cal):
    """Invert calibration so tests can state voice scores on the calibrated scale."""
    return {d: CFG.acoustic_mean[d] + (cal[d] - 0.5) / CFG.spread * CFG.acoustic_std[d]
            for d in ("valence", "arousal", "dominance")}


def make(start, voice_cal, words, n_words=10, intensity=0.8):
    return {"start": start, "end": start + 4.0, "n_words": n_words, "text": "x " * n_words,
            "voice_raw": raw_for(voice_cal) if voice_cal else {},
            "words": dict(words, confidence=0.9, lexical_intensity=intensity,
                          sarcasm_possible=False, emotion="happy") if words else None,
            "prosody": {"speech_ratio": 0.9, "snr_db": 30, "clipping": 0.0}}


def test_p_incon_monotonic():
    ps = [p_incongruent(d, CFG) for d in np.linspace(0, 0.8, 30)]
    assert all(b >= a - 1e-9 for a, b in zip(ps, ps[1:]))
    assert ps[0] < 0.1 and ps[-1] > 0.9


def test_congruent_agreement():
    v = {"valence": 0.7, "arousal": 0.65, "dominance": 0.6}
    out = fuse_utterances([make(0, v, v)], CFG)[0]
    assert out["status"] == "congruent" and out["conflict"] is None
    assert out["label"] == "energized"


def test_flat_delivery_conflict_is_reported_not_averaged():
    words = {"valence": 0.85, "arousal": 0.8, "dominance": 0.65}   # "I'm SO excited to share this!"
    voice = {"valence": 0.4, "arousal": 0.25, "dominance": 0.45}   # monotone, low energy
    out = fuse_utterances([make(0, voice, words)], CFG)[0]
    assert out["status"] == "incongruent"
    assert out["conflict"]["type"] in ("flat_delivery", "possible_sarcasm")
    # perceived arousal follows the voice (prosody dominance), not the words
    assert out["perceived"]["arousal"] < 0.45


def test_neutral_words_are_not_a_conflict():
    """Informational sentences carry no emotion, so an energetic voice adds information instead of contradicting."""
    words = {"valence": 0.5, "arousal": 0.4, "dominance": 0.5}
    voice = {"valence": 0.75, "arousal": 0.8, "dominance": 0.6}
    out = fuse_utterances([make(0, voice, words, intensity=0.05)], CFG)[0]
    assert out["status"] in ("uncertain", "congruent", "voice_adds")
    assert out["conflict"] is None
    assert out["perceived"]["arousal"] > 0.65   # the voice decides


def test_tense_voice_on_neutral_words_is_flagged():
    """Neutral content in a tense voice is the one neutral-text case worth flagging (nerves)."""
    words = {"valence": 0.5, "arousal": 0.4, "dominance": 0.5}
    voice = {"valence": 0.3, "arousal": 0.85, "dominance": 0.5}
    out = fuse_utterances([make(0, voice, words, intensity=0.05)], CFG)[0]
    assert out["status"] == "incongruent" and out["conflict"]["type"] == "tense_delivery"


def test_residual_z_is_directional():
    words = {"valence": 0.85, "arousal": 0.6, "dominance": 0.6}
    happy = fuse_utterances([make(0, {"valence": 0.75, "arousal": 0.65, "dominance": 0.6}, words)], CFG)[0]
    sour = fuse_utterances([make(0, {"valence": 0.2, "arousal": 0.6, "dominance": 0.55}, words)], CFG)[0]
    assert happy["residual_z"]["valence"] > sour["residual_z"]["valence"]
    assert sour["p_incongruent"] > happy["p_incongruent"]
    assert sour["conflict"]["type"] == "possible_sarcasm"


def test_v1_distance_method_still_available():
    cfg = FusionConfig(method="distance")
    words = {"valence": 0.85, "arousal": 0.8, "dominance": 0.65}
    voice = {"valence": 0.4, "arousal": 0.25, "dominance": 0.45}
    out = fuse_utterances([make(0, voice, words)], cfg)[0]
    assert out["status"] == "incongruent" and out["residual_z"] is None


def test_config_roundtrip_from_dict():
    import dataclasses
    cfg = FusionConfig.from_dict(dict(dataclasses.asdict(FusionConfig()), unknown_key=1))
    assert isinstance(cfg.gmm_congruent, tuple) and cfg.method == "residual"


def test_short_utterance_is_uncertain():
    words = {"valence": 0.9, "arousal": 0.8, "dominance": 0.6}
    voice = {"valence": 0.3, "arousal": 0.2, "dominance": 0.4}
    u = make(0, voice, words, n_words=2)
    u["end"] = u["start"] + 0.9
    out = fuse_utterances([u], CFG)[0]
    assert out["status"] == "uncertain" and out["conflict"] is None


def test_single_channel_and_summary():
    v = {"valence": 0.5, "arousal": 0.5, "dominance": 0.5}
    fused = fuse_utterances([make(0, v, None), make(4, v, None)], CFG)
    assert all(f["status"] == "single_channel" for f in fused)
    s = summarize(fused, 8.0)
    assert s["utterances"] == 2 and s["incongruent_share"] == 0.0


# --------------------------------------------------------- full pipeline
@pytest.mark.skipif(shutil.which("ffmpeg") is None,
                    reason="ffmpeg not installed")
def test_pipeline_end_to_end(tmp_path, monkeypatch):
    from services import pipeline

    x = tone_track([(0.4, 0, 0), (3.0, 0.3, 140), (0.7, 0, 0), (3.5, 0.25, 120), (0.5, 0, 0)])
    src = str(tmp_path / "talk.wav")
    write_wav(src, x)

    class FakeGemini:
        def __init__(self, key):
            assert key == "k" * 30

        def transcribe(self, audio, duration):
            assert len(audio) > 1000
            return {"language": "en", "utterances": [
                {"start": 0.3, "end": 3.5, "text": "I am so excited to show you this um"},
                {"start": 4.0, "end": 7.7, "text": "Our revenue went up by forty percent"}]}

        def rate_text_affect(self, texts):
            return [{"valence": 0.9, "arousal": 0.85, "dominance": 0.6, "emotion": "excited",
                     "lexical_intensity": 0.9, "sarcasm_possible": False, "confidence": 0.9},
                    {"valence": 0.7, "arousal": 0.5, "dominance": 0.6, "emotion": "proud",
                     "lexical_intensity": 0.5, "sarcasm_possible": False, "confidence": 0.8}][:len(texts)]

        def coaching_feedback(self, fused, summary, pace):
            return {"summary": "ok", "strengths": [], "improvement_areas": [], "coaching_tips": [],
                    "delivery_alignment": ""}

    class FakeModel:
        model_id = "fake"

        def predict_windows(self, audio, windows):
            return raw_for({"valence": 0.4, "arousal": 0.2, "dominance": 0.45})   # flat voice

    monkeypatch.setattr(pipeline, "GeminiService", FakeGemini)
    monkeypatch.setattr(pipeline, "get_acoustic_model", lambda: FakeModel())
    steps = []
    result = pipeline.analyze_upload(src, str(tmp_path / "work"), "k" * 30,
                                     progress=lambda m, f: steps.append(f))
    assert steps == sorted(steps) and steps[-1] == 1.0
    utts = result["affect"]["utterances"]
    assert len(utts) == 2
    assert utts[0]["status"] == "incongruent"            # excited words, flat voice
    assert utts[0]["conflict"]["type"] in ("flat_delivery", "possible_sarcasm")
    assert result["speech_clarity"]["filler_count"] == 1
    assert result["transcription_data"][0]["text"].startswith("I am so excited")
    assert set(result) >= {"emotion_segments", "transcription_data", "gemini_analysis",
                           "emotion_metrics", "speech_clarity", "wps_data", "affect"}


def test_polarity_method_flags_opposite_polarity():
    cfg = FusionConfig(method="polarity",
                       polarity_voice={"intercept": -45.0, "coef": {"valence": 100.0, "arousal": 0.0, "dominance": 0.0}},
                       polarity_words={"intercept": 0.0, "coef": {"valence": 3.0, "arousal": 0.0, "dominance": 0.0}})
    words_pos = {"valence": 0.85, "arousal": 0.6, "dominance": 0.6}
    sour = fuse_utterances([make(0, {"valence": 0.2, "arousal": 0.6, "dominance": 0.5}, words_pos)], cfg)[0]
    sweet = fuse_utterances([make(0, {"valence": 0.85, "arousal": 0.6, "dominance": 0.55}, words_pos)], cfg)[0]
    assert sour["p_incongruent"] > 0.5 > sweet["p_incongruent"]
    assert sour["status"] == "incongruent" and sour["conflict"]["type"] == "possible_sarcasm"


def test_short_line_whose_ends_snap_to_one_pause_keeps_its_words():
    sr = seg.SR
    x = np.full(8 * sr, 1e-4, np.float32)
    for s, e in ((0.2, 2.4), (3.6, 7.6)):
        t = np.arange(int(s * sr), int(e * sr))
        x[t] = 0.3 * np.sin(2 * np.pi * 180 * t / sr)
    raw = [{"start": 0.2, "end": 2.4, "text": "Good morning,"}, {"start": 2.7, "end": 3.2, "text": "everyone."},
           {"start": 3.6, "end": 7.6, "text": "Thanks for coming today."}]
    utts, ok = seg.build_utterances(raw, seg.detect_speech(x), 8.0)
    assert ok and " ".join(u.text for u in utts) == "Good morning, everyone. Thanks for coming today."
