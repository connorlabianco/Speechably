"""
Score any acoustic model on a manifest's test split, using the same
inference code the app runs (backend/services/acoustic_model.py).

Run this BEFORE fine-tuning, so you know what the baseline actually gets on
your data, and again after.

  python evaluate_ser.py --manifest data/manifest.csv --split test
  python evaluate_ser.py --manifest data/own_manifest.csv --split test --model runs/wavlm-bp-own/best

Also prints CCC by source and by speaker. One bad speaker or microphone can
hide behind a decent average.
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services.acoustic_model import AcousticModel, DEFAULT_MODEL  # noqa: E402
from finetune_ser import load_audio  # noqa: E402

DIMS = ["arousal", "valence", "dominance"]


def ccc(p, g):
    pm, gm = p.mean(), g.mean()
    return 2 * ((p - pm) * (g - gm)).mean() / (p.var() + g.var() + (pm - gm) ** 2 + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max_seconds", type=float, default=15.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", help="optional CSV of per-file predictions")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    df = df[(df.split == a.split) & df[DIMS].notna().all(axis=1)]
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=0)
    m = AcousticModel(a.model, categorical_id="")
    preds = []
    for i, r in enumerate(df.itertuples()):
        x = load_audio(r.path)[: int(a.max_seconds * 16000)]
        preds.append(m.predict(x))
        if i % 200 == 0:
            print(f"{i}/{len(df)}", flush=True)
    for d in DIMS:
        df[f"pred_{d}"] = [p[d] for p in preds]

    report = {"model": a.model, "n": len(df)}
    for d in DIMS:
        report[f"ccc_{d}"] = round(float(ccc(df[f"pred_{d}"].values, df[d].values)), 4)
        # These means/stds feed services/fusion.FusionConfig.acoustic_mean/std
        report[f"pred_mean_{d}"] = round(float(df[f"pred_{d}"].mean()), 4)
        report[f"pred_std_{d}"] = round(float(df[f"pred_{d}"].std()), 4)
    print(json.dumps(report, indent=2))
    for key in ("source", "speaker"):
        if key in df and df[key].nunique() > 1:
            g = df.groupby(key).filter(lambda x: len(x) >= 10).groupby(key)
            per = g.apply(lambda x: pd.Series({d: ccc(x[f"pred_{d}"].values, x[d].values) for d in DIMS}))
            print(f"\nCCC by {key} (groups with 10+ clips):\n{per.round(3).describe().to_string()}")
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
