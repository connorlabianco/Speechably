"""
Runs the distilled voice model and the words model over CREMA-ASIS and saves what compare_heads.py needs.

  python crema_asis_features.py --data <folder with the dataset's parquet files> --base <wavlm-base-plus folder> \
      --student best.pt --text_model <folder from finetune_text_vad.py> --out features

One table per split (train, val, test) with the voice scores and word scores, and one array with the voice model's inner
features. Clips are cut to a multiple of 0.1 s so that clips of one length can share a batch.
"""
import argparse
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend", "services")]
SR, STEP = 16000, 1600
COLUMNS = ["output_name", "ActorID", "acoustic", "semantic", "output_text", "transcript", "wer"]


def decode(data):
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    n, keep = len(x), max(len(x) // STEP * STEP, SR // 2)
    return x[:keep] if n >= keep else np.pad(x, (0, keep - n)), n / SR


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "student", "text_model", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="clips per file, for a quick check")
    a = ap.parse_args()
    from teacher_targets import load_original
    from train_student import Student
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(a.student, map_location="cpu")
    model = Student(a.base, load_original())
    model.load_state_dict(state.get("model", state), strict=True)
    model.eval().to(device)
    os.environ["TEXT_AFFECT_MODEL"] = a.text_model
    from text_affect import TextAffectModel
    words = TextAffectModel()
    os.makedirs(a.out, exist_ok=True)
    for split in a.splits:
        tables, scores, inner = [], [], []
        for f in sorted(glob.glob(f"{a.data}/{split}-*.parquet")):
            t = pq.read_table(f, columns=COLUMNS + ["audio"])
            t = t.slice(0, a.limit) if a.limit else t
            clips = [decode(r["bytes"]) for r in t["audio"].to_pylist()]
            m, length = t.select(COLUMNS).to_pandas(), np.array([len(x) for x, _ in clips])
            m["dur"] = [d for _, d in clips]
            y, h = np.zeros((len(m), 3), "f4"), np.zeros((len(m), 2048), "f2")
            for n in np.unique(length):
                i = np.where(length == n)[0]
                for j in np.array_split(i, int(np.ceil(len(i) * n / (240 * SR)))):
                    with torch.no_grad():
                        p = model.pooled(torch.from_numpy(np.stack([clips[k][0] for k in j])).to(device))
                        y[j], h[j] = model.reg(p).float().cpu().numpy(), p.float().cpu().numpy()
            tables.append(m)
            scores.append(y)
            inner.append(h)
        m = pd.concat(tables, ignore_index=True)
        m[["fast_arousal", "fast_dominance", "fast_valence"]] = np.concatenate(scores)
        text = m.transcript.fillna("").map(lambda q: q if q.strip() else ".")
        u = sorted(text.unique())
        z = pd.DataFrame(words.predict_z(u), index=u, columns=words.dims).loc[text.values]
        for d in words.dims:
            m[f"asr_{d}_z"] = z[d].to_numpy()
        m.to_parquet(f"{a.out}/{split}.parquet")
        np.save(f"{a.out}/{split}_fast_pooled.npy", np.concatenate(inner))
        print(split, len(m), "clips", flush=True)


if __name__ == "__main__":
    main()
