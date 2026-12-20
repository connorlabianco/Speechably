"""
Voice predictions from an exported ONNX model on CREMA-D clips, with the app's own pre/post steps:
pad clips shorter than 0.5 s with zeros, run, clip each score to [0, 1] (as AcousticModel.predict).
  python voice_onnx_preds.py --model export/voice/voice_q4.onnx --manifest eval/cremad_voice_preds.csv \
      --split test --shard 0 --nshards 6 --out export/voice/preds/q4_0.csv
"""
import argparse
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf

ORDER = ("arousal", "dominance", "valence")   # model output order (config.id2label)
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.manifest)
    df = df[df.split == a.split].reset_index(drop=True)
    df = df.iloc[a.shard::a.nshards]
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    rows = []
    for i, r in enumerate(df.itertuples()):
        x, sr = sf.read(r.path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        assert sr == SR, (r.path, sr)
        if len(x) < SR // 2:
            x = np.pad(x, (0, SR // 2 - len(x)))
        t0 = time.perf_counter()
        y = sess.run(None, {"audio": x[None].astype(np.float32)})[0][0]
        dt = time.perf_counter() - t0
        rows.append({"file": r.file, **{f"raw_{d}": float(np.clip(v, 0, 1)) for d, v in zip(ORDER, y)},
                     **{f"unclipped_{d}": float(v) for d, v in zip(ORDER, y)}, "seconds": dt, "dur": len(x) / SR})
        if i % 200 == 0:
            print(i, len(df), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
