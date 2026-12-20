"""
Word error rate of the browser Whisper checkpoint (Transformers.js, several dtypes) against the
current server reference (faster-whisper base.en, int8), on LibriSpeech clips with ground truth.
  python whisper_eval.py --manifest data/librispeech_dummy/manifest.csv --js js_results.json --out whisper_report.json
"""
import argparse
import json
import re
import time

import jiwer
import pandas as pd


def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--js", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(a.manifest)
    refs = [norm(t) for t in df.text]
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
    from services.transcribe_local import FILLER_PROMPT
    from faster_whisper import WhisperModel
    t0 = time.time()
    fw = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=a.threads)
    load = time.time() - t0
    rep = {"n_clips": len(df), "audio_seconds": float(df.seconds.sum())}
    hyps = {}
    for tag, prompt in (("app_prompt", FILLER_PROMPT), ("no_prompt", None)):
        hyp, t1 = [], time.time()
        for p in df.path:
            segs, _ = fw.transcribe(p, language="en", beam_size=1, word_timestamps=True,
                                    condition_on_previous_text=False, vad_filter=False, initial_prompt=prompt)
            hyp.append(norm(" ".join(s.text for s in segs)))
        hyps[tag] = hyp
        rep[f"faster_whisper_base_en_int8_{tag}"] = {"wer": jiwer.wer(refs, hyp), "load_s": load,
                                                     "rtf": (time.time() - t1) / df.seconds.sum()}
    hyp = hyps["app_prompt"]
    js = json.load(open(a.js))
    for name, r in js.items():
        if "error" in r:
            rep[f"transformersjs_{name}"] = {"error": r["error"]}
            continue
        h = [norm(r["transcripts"][i]["text"]) for i in df.id]
        rep[f"transformersjs_{name}"] = {"wer": jiwer.wer(refs, h), "wer_vs_faster_whisper_app": jiwer.wer(hyp, h),
                                         "wer_vs_faster_whisper_no_prompt": jiwer.wer(hyps["no_prompt"], h),
                                         "load_ms": r["load_ms"], "rtf": r["rtf"],
                                         "word_timestamps": r["word_timestamps"],
                                         "bad_word_timestamps": r["bad_word_timestamps"],
                                         "dtype": r["dtype"]}
    json.dump(rep, open(a.out, "w"), indent=2)
    for k, v in rep.items():
        if isinstance(v, dict):
            print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "dtype"})


if __name__ == "__main__":
    main()
