"""
Zero-shot check on real sarcastic speech (MUStARD, Castro et al. 2019).

Applies the fusion config fitted by bench_incongruence.py, unchanged, to 690
TV-show utterances (345 sarcastic) and asks whether the disagreement score
ranks sarcastic lines above sincere ones. Nothing is fitted on MUStARD.

Sarcasm in sitcom dialogue is often carried by context, timing and the face
rather than by tone alone, and the voice model never saw laugh-track TV audio,
so this is a hard, honest out-of-domain test, not a headline number.

  python eval_mustard.py --preds eval/mustard_preds.csv --config eval/incongruence/fusion_config.json \
      --out eval/mustard
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from bench_incongruence import auroc, auprc, cluster_bootstrap, residual_z_all, score_from_z, v1_scores  # noqa: E402
from services import fusion as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.preds)
    cfg = F.FusionConfig.from_dict(json.load(open(a.config)))
    y = df.sarcasm.values
    scores = {
        "v2_polarity": np.array([F.polarity_p({d: r[f"raw_{d}"] for d in F.DIMS}, {d: r[f"w_{d}"] for d in F.DIMS}, cfg)
                                 for _, r in df.iterrows()]),
        "v2_residual": score_from_z(residual_z_all(df, cfg), cfg),
        "v1_distance_shipped": v1_scores(df, F.FusionConfig(method="distance"))[0],
        "words_valence_only": df.w_valence.values,          # do positive words alone predict sarcasm?
        "voice_valence_only": -df.raw_valence.values,        # does a negative-sounding voice alone?
    }
    res = {"n": int(len(df)), "positives": int(y.sum()), "speakers": int(df.speaker.nunique()), "methods": {}}
    for name, s in scores.items():
        boot = cluster_bootstrap(df.assign(_s=s, label=y), lambda d: auroc(d._s, d.label), reps=a.reps)
        res["methods"][name] = {"auroc": auroc(s, y), "auroc_ci95": [float(np.percentile(boot, 2.5)),
                                                                     float(np.percentile(boot, 97.5))],
                                "auprc": auprc(s, y),
                                "by_show": {sh: auroc(s[df.show.values == sh], y[df.show.values == sh])
                                            for sh in sorted(df.show.unique())
                                            if len(set(y[df.show.values == sh])) == 2}}
        print(f"{name:24s} AUROC {res['methods'][name]['auroc']:.3f} "
              f"[{res['methods'][name]['auroc_ci95'][0]:.3f}, {res['methods'][name]['auroc_ci95'][1]:.3f}]")
    with open(os.path.join(a.out, "mustard_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
