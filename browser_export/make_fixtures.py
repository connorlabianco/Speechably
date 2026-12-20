"""
Redistributable test fixtures for porting the Speechably pipeline to the browser. Every expected value
comes from running the shipped Python code (backend/services/*, backend/fusion_config.json) and the
original PyTorch models; ONNX outputs are recorded beside them so a port can check its tolerance.

Audio: LibriSpeech clips (CC BY 4.0, hf-internal-testing/librispeech_asr_dummy) and synthetic signals.
Sentences: written for these fixtures. No restricted datasets, no personal recordings.

  python make_fixtures.py --root . --out fixtures --voice-onnx export/voice --text-onnx export/text
"""
import argparse
import dataclasses
import glob
import itertools
import json
import os
import sys
import wave

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
SR = 16000

SENTENCES = [
    "I am absolutely thrilled with how this turned out.",
    "Thank you so much, this means the world to me.",
    "This is the worst day I have had in years.",
    "I am furious that nobody told me about the change.",
    "I'm fine.",
    "Okay.",
    "The meeting is at three o'clock in room two.",
    "Please send the report by Friday.",
    "I guess it could have gone worse, honestly.",
    "Wow, great, another flat tyre. Just what I needed.",
    "I'm so sorry for your loss; we are all thinking of you.",
    "We won the championship and the whole town is celebrating tonight!",
    ".",
    "Café prices rose 12% — that's “interesting”, isn't it?",
    " ".join(["The committee reviewed every line of the proposal, the budget, the schedule and the risks,"] * 8),
]


def write_wav(path, x):
    x = np.clip(np.round(np.asarray(x, np.float64) * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())


def jsonable(o):
    if dataclasses.is_dataclass(o):
        return jsonable(dataclasses.asdict(o))
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def make_audio(root, out):
    man = pd.read_csv(os.path.join(root, "data", "librispeech_dummy", "manifest.csv")).sort_values("seconds")
    import soundfile as sf
    pick = {"speech_short": man[man.seconds >= 2.0].iloc[0], "speech_medium": man.iloc[len(man) // 2],
            "speech_long": man.iloc[-1]}
    meta, rng = {}, np.random.default_rng(0)
    for name, r in pick.items():
        x, sr = sf.read(r.path, dtype="float32"); assert sr == SR
        write_wav(os.path.join(out, f"{name}.wav"), x)
        meta[name] = {"source": f"LibriSpeech {r.id} (CC BY 4.0)", "transcript": r.text}
    short, _ = sf.read(pick["speech_short"].path, dtype="float32")
    sig = np.sqrt(np.mean(short ** 2))
    noise = rng.standard_normal(len(short)).astype(np.float32)
    write_wav(os.path.join(out, "speech_noisy_5db.wav"), short + noise * sig / np.sqrt(10 ** 0.5))
    meta["speech_noisy_5db"] = {"source": "speech_short + white noise at 5 dB SNR (seed 0)"}
    write_wav(os.path.join(out, "speech_tiny_0p4s.wav"), short[: int(0.4 * SR)])
    meta["speech_tiny_0p4s"] = {"source": "first 0.4 s of speech_short (below the 0.5 s pad length)"}
    write_wav(os.path.join(out, "silence_2s.wav"), np.zeros(2 * SR, np.float32))
    meta["silence_2s"] = {"source": "digital silence"}
    write_wav(os.path.join(out, "noise_2s.wav"), 0.03 * rng.standard_normal(2 * SR))
    meta["noise_2s"] = {"source": "white noise, RMS 0.03 (seed 1 stream)"}
    t = np.arange(2 * SR) / SR
    write_wav(os.path.join(out, "clipped_tone_2s.wav"), np.clip(1.5 * np.sin(2 * np.pi * 220 * t), -1, 1))
    meta["clipped_tone_2s"] = {"source": "220 Hz sine driven into clipping"}
    return meta


class Recorder:
    """Wraps AcousticModel.predict to record every window the pipeline scores."""
    def __init__(self, model):
        self.model, self.calls = model, []
        self._orig = model.predict

    def __call__(self, clip):
        out = self._orig(clip)
        self.calls.append({"samples": int(len(clip)), "raw": {k: v for k, v in out.items() if k != "category_probs"},
                           "_clip": clip})
        return out


def onnx_voice(paths, clip):
    import onnxruntime as ort
    x = clip.astype(np.float32)
    if len(x) < SR // 2:
        x = np.pad(x, (0, SR // 2 - len(x)))
    res = {}
    for name, p in paths.items():
        so = ort.SessionOptions(); so.add_session_config_entry("session.disable_quant_qdq", "1")
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        y = s.run(None, {"audio": x[None]})[0][0]
        res[name] = {"arousal": float(y[0]), "dominance": float(y[1]), "valence": float(y[2]),
                     "clipped_to_0_1": {k: float(np.clip(v, 0, 1)) for k, v in zip(("arousal", "dominance", "valence"), y)}}
    return res


def fusion_cases(cfg):
    from services import fusion as F
    dims = F.DIMS

    def pv(raw):
        return float(F._sigmoid(cfg.polarity_voice["intercept"] + sum(cfg.polarity_voice["coef"][d] * raw[d] for d in dims)))

    def pw(w):
        return float(F._sigmoid(cfg.polarity_words["intercept"] + sum(cfg.polarity_words["coef"][d] * (w[d] - 0.5) / 0.18 for d in dims)))

    def run(name, utts, note):
        out = F.fuse_utterances(utts, cfg)
        inter = []
        for u in utts:
            i = {"voice_calibrated_unsmoothed": F.calibrate_voice(u["voice_raw"], cfg) if u.get("voice_raw") else None,
                 "voice_reliability": F.voice_reliability(u.get("prosody", {}), u["end"] - u["start"]) if u.get("voice_raw") else 0.0}
            if u.get("voice_raw") and u.get("words"):
                w = {d: u["words"][d] for d in dims}
                i.update({"p_voice_positive": pv(u["voice_raw"]), "p_words_positive": pw(w),
                          "p_contradiction_full": F.polarity_p(u["voice_raw"], w, cfg),
                          "words_z": {d: (w[d] - 0.5) / 0.18 for d in dims}})
            inter.append(i)
        return {"name": name, "note": note, "input": utts, "intermediate": inter, "output": out,
                "summary": F.summarize(out, max(u["end"] for u in utts))}

    def utt(raw, words, n_words=8, dur=3.0, prosody=None, start=0.0, lex=None, conf=0.85):
        u = {"start": start, "end": start + dur, "n_words": n_words, "text": "fixture " * n_words,
             "voice_raw": raw, "prosody": prosody or {"speech_ratio": 1.0, "snr_db": 30.0, "clipping": 0.0}}
        if words is not None:
            lx = lex if lex is not None else float(np.clip(max(abs((words["valence"] - .5) / .18), abs((words["arousal"] - .5) / .18)) / 2, 0, 1))
            u["words"] = {**words, "confidence": conf, "lexical_intensity": lx, "sarcasm_possible": False}
        return u

    grid = [0.15, 0.35, 0.5, 0.65, 0.85]
    found = {}
    for v, a, d, wv, wa in itertools.product(grid, grid, grid, grid, grid):
        raw = {"valence": v, "arousal": a, "dominance": d}
        words = {"valence": wv, "arousal": wa, "dominance": 0.5}
        o = F.fuse_utterances([utt(raw, words)], cfg)[0]
        key = o["status"] + ("/" + o["conflict"]["type"] if o["conflict"] else "")
        found.setdefault(key, (raw, words))
    cases = []
    for key, (raw, words) in sorted(found.items()):
        cases.append(run(f"single_{key.replace('/', '_')}", [utt(raw, words)], f"one clean 3 s utterance, 8 words -> {key}"))
    inc = found.get(next(k for k in found if k.startswith("incongruent")))
    cases.append(run("uncertain_short_voice", [utt(inc[0], inc[1], dur=1.0)], "a mismatch on 1.0 s of audio: voice reliability too low"))
    cases.append(run("uncertain_few_words", [utt(inc[0], inc[1], n_words=2)], "a mismatch with only 2 words"))
    cases.append(run("uncertain_noisy", [utt(inc[0], inc[1], prosody={"speech_ratio": 0.6, "snr_db": 8.0, "clipping": 0.0})],
                     "a mismatch at 8 dB SNR"))
    cases.append(run("single_channel_no_words", [utt(inc[0], None)], "voice only (no transcript rating)"))
    cases.append(run("single_channel_no_voice", [{**utt(inc[0], inc[1]), "voice_raw": {}}], "words only (no voice window)"))
    neutral = {"valence": 0.5, "arousal": 0.5, "dominance": 0.5}
    cases.append(run("neutral_words_expressive_voice", [utt({"valence": 0.85, "arousal": 0.85, "dominance": 0.65}, neutral)],
                     "lexically neutral words with an expressive voice"))
    cases.append(run("voice_adds_near_neutral_words",
                     [utt({"valence": 0.95, "arousal": 0.6, "dominance": 0.5}, {"valence": 0.42, "arousal": 0.5, "dominance": 0.5})],
                     "words lean slightly negative but are lexically neutral (intensity < 0.25); a bright voice adds information"))
    track = [utt({"valence": v, "arousal": a, "dominance": 0.6}, {"valence": w, "arousal": 0.55, "dominance": 0.5},
                 start=3.2 * i, dur=3.0) for i, (v, a, w) in enumerate([(0.3, 0.5, 0.8), (0.32, 0.6, 0.75), (0.7, 0.7, 0.8), (0.28, 0.4, 0.3)])]
    cases.append(run("track_smoothing_4_utterances", track, "4 utterances: the voice track is smoothed (tau 3 s) before comparison"))
    statuses = {o["status"] for c in cases for o in c["output"]}
    missing = {"congruent", "incongruent", "uncertain", "voice_adds", "single_channel"} - statuses
    assert not missing, f"fusion fixtures miss statuses: {missing}"
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice-onnx", required=True)
    ap.add_argument("--text-onnx", required=True)
    ap.add_argument("--only-fusion", action="store_true", help="rewrite expected/fusion.json only")
    a = ap.parse_args()
    if a.only_fusion:
        from services import fusion as F
        cfg = F.FusionConfig.from_dict(json.load(open(os.path.join(HERE, "..", "backend", "fusion_config.json"))))
        cases = fusion_cases(cfg)
        json.dump(jsonable({"config": dataclasses.asdict(cfg), "cases": cases}),
                  open(os.path.join(a.out, "expected", "fusion.json"), "w"), indent=1)
        idx = json.load(open(os.path.join(a.out, "index.json"))); idx["fusion"] = [c["name"] for c in cases]
        json.dump(idx, open(os.path.join(a.out, "index.json"), "w"), indent=1)
        print([(c["name"], [o["status"] for o in c["output"]]) for c in cases])
        return
    for sub in ("audio", "expected"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    from services import fusion as F
    from services import pipeline as PL
    from services.audio_service import ExtractedAudio, load_wav
    from services.acoustic_model import get_acoustic_model
    from services.text_affect import get_text_affect_model
    cfg = F.FusionConfig.from_dict(json.load(open(os.path.join(HERE, "..", "backend", "fusion_config.json"))))

    audio_meta = make_audio(a.root, os.path.join(a.out, "audio"))
    voice_paths = {os.path.basename(p)[6:-5]: p for p in sorted(glob.glob(os.path.join(a.voice_onnx, "voice_*.onnx")))}
    text_paths = {os.path.basename(p)[5:-5]: p for p in sorted(glob.glob(os.path.join(a.text_onnx, "text_*.onnx")))}

    class LocalWav:
        def extract(self, path, out_dir):
            return ExtractedAudio(wav_path=path, mp3_path=path, duration=len(load_wav(path)) / SR)
    PL.AudioService = LocalWav
    model = get_acoustic_model(); model.load()
    rec = Recorder(model); model.predict = rec

    index = {"audio": {}, "fusion": [], "text": "expected/text.json", "versions": {}}
    for name in audio_meta:
        path = os.path.join(a.out, "audio", f"{name}.wav")
        x = load_wav(path)
        from services.segmentation import detect_speech
        vad = detect_speech(x)
        pre = {"samples": int(len(x)), "duration_s": len(x) / SR, "rms": float(np.sqrt(np.mean(x ** 2))),
               "vad": {"noise_floor_db": vad.noise_floor_db, "threshold_db": vad.threshold_db,
                       "speech_frames": int(vad.speech.sum()), "regions": vad.regions(), "pauses_0_25s": vad.pauses(0.25)}}
        rec.calls.clear()
        try:
            res = PL.analyze_upload(path, a.out, None, fusion_cfg=cfg)
            err = None
        except Exception as e:  # noqa: BLE001 - expected for silence
            res, err = None, {"type": type(e).__name__, "code": getattr(e, "code", None), "message": str(e)}
        windows = []
        for c in rec.calls:
            windows.append({"samples": c["samples"], "pytorch_raw_clipped": c["raw"], "onnx": onnx_voice(voice_paths, c.pop("_clip"))})
        doc = {"file": f"audio/{name}.wav", "provenance": audio_meta[name], "preprocessing": pre,
               "voice_windows": windows, "pipeline_output": res, "pipeline_error": err}
        json.dump(jsonable(doc), open(os.path.join(a.out, "expected", f"{name}.json"), "w"), indent=1)
        index["audio"][name] = f"expected/{name}.json"
        print(name, "error" if err else f"{len(res['affect']['utterances'])} utterances", len(windows), "windows", flush=True)

    # text
    tm = get_text_affect_model(); tm.load()
    z = tm.predict_z(SENTENCES)
    rated = tm.rate(SENTENCES)
    import onnxruntime as ort
    tok = tm.tok
    tx = []
    so = ort.SessionOptions(); so.add_session_config_entry("session.disable_quant_qdq", "1")
    sess = {k: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for k, p in text_paths.items()}
    for s, zz, r in zip(SENTENCES, z, rated):
        enc = tok(s, truncation=True, max_length=tm.meta.get("max_len", 128), return_tensors="np")
        feeds = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
        tx.append({"text": s, "input_ids": enc["input_ids"][0].tolist(), "n_tokens": int(enc["input_ids"].shape[1]),
                   "truncated": len(tok(s)["input_ids"]) > tm.meta.get("max_len", 128),
                   "pytorch_z": dict(zip(tm.dims, map(float, zz))), "app_rating": r,
                   "onnx_z": {k: dict(zip(tm.dims, map(float, se.run(None, feeds)[0][0]))) for k, se in sess.items()}})
    json.dump(jsonable({"dims": tm.dims, "max_len": tm.meta.get("max_len", 128),
                        "score_rule": "score = clip(0.5 + 0.18 * z, 0, 1); lexical_intensity = clip(max(|z_v|, |z_a|) / 2, 0, 1); confidence = 0.85 if words >= 4 else 0.6",
                        "sentences": tx}), open(os.path.join(a.out, "expected", "text.json"), "w"), indent=1)

    # fusion
    cases = fusion_cases(cfg)
    json.dump(jsonable({"config": dataclasses.asdict(cfg), "cases": cases}),
              open(os.path.join(a.out, "expected", "fusion.json"), "w"), indent=1)
    index["fusion"] = [c["name"] for c in cases]
    import onnxruntime, torch, transformers, faster_whisper
    index["versions"] = {"onnxruntime": onnxruntime.__version__, "torch": torch.__version__,
                         "transformers": transformers.__version__, "faster_whisper": faster_whisper.__version__,
                         "voice_model": f"{model.model_id}@{model.revision}", "text_model": "runs/text-vad-roberta (connorlabianco/speechably-text-vad)"}
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print("fusion cases:", index["fusion"])


if __name__ == "__main__":
    main()
