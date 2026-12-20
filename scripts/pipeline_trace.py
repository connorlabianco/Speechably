"""
Stage-by-stage trace of the Python pipeline on the fixture clips, for checking the browser port.
Records the raw Whisper rows the browser would also start from, then every later stage unrounded.
  python pipeline_trace.py --fixtures fixtures --out trace.json
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["SPEECHABLY_BACKEND"])
from services.audio_service import load_wav  # noqa: E402
from services.segmentation import detect_speech, build_utterances  # noqa: E402
from services.prosody import utterance_prosody  # noqa: E402
from services.acoustic_model import get_acoustic_model  # noqa: E402
from services.text_affect import get_text_affect_model  # noqa: E402
from services.transcribe_local import get_local_transcriber  # noqa: E402
from services.fusion import FusionConfig, fuse_utterances  # noqa: E402


def j(o):
    if isinstance(o, dict):
        return {k: j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [j(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = FusionConfig.from_dict(json.load(open(a.config)))
    am = get_acoustic_model(); am.load()
    tm = get_text_affect_model(); tm.load()
    wh = get_local_transcriber()
    out = {}
    for f in sorted(os.listdir(os.path.join(a.fixtures, "audio"))):
        x = load_wav(os.path.join(a.fixtures, "audio", f))
        dur = len(x) / 16000
        vad = detect_speech(x)
        raw = wh.transcribe(x, dur)["utterances"]
        utts, text_ok = build_utterances(raw, vad, dur)
        recs = []
        for u in utts:
            wins = u.windows or [(u.start, u.end)]
            per = []
            for s, e in wins:
                c = x[int(s * 16000):int(e * 16000)]
                per.append(None if len(c) < int(0.3 * 16000) else {k: v for k, v in am.predict(c).items() if k != "category_probs"})
            vr = am.predict_windows(x, wins)
            n = u.n_words
            recs.append({"start": round(u.start, 2), "end": round(u.end, 2), "text": u.text, "n_words": n,
                         "voice_raw": {k: round(v, 4) for k, v in vr.items() if k != "category_probs"},
                         "prosody": utterance_prosody(x, vad, u.start, u.end),
                         "_start": u.start, "_end": u.end, "_windows": wins, "_window_raw": per})
        if text_ok:
            for r, rating in zip(recs, tm.rate([r["text"] for r in recs])):
                r["words"] = rating
        fused = fuse_utterances([{k: v for k, v in r.items() if not k.startswith("_")} for r in recs], cfg)
        out[f] = {"raw_rows": raw, "vad": {"noise_floor": vad.noise_floor_db, "threshold": vad.threshold_db,
                                           "speech": [bool(b) for b in vad.speech], "regions": vad.regions(),
                                           "pauses": vad.pauses()},
                  "text_ok": text_ok, "records": recs, "fused": fused}
        print(f, len(raw), "rows ->", len(recs), "utterances", [r["status"] for r in fused], flush=True)
    json.dump(j(out), open(a.out, "w"))


if __name__ == "__main__":
    main()
