"""
Simple baseline for the words model: TF-IDF features and ridge regression on the same EmoBank split.
The feature set and the ridge penalty are chosen on dev; test is scored once, next to the fine-tuned model.

  python training/text_baseline.py --emobank data/emobank.csv --test_predictions runs/text-vad/test_predictions.csv --out reports/words_model.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline, make_union

DIMS = {"V": "valence", "A": "arousal", "D": "dominance"}


def ccc(x, y):
    """Concordance correlation: 1 only when predictions match in order, scale and level."""
    return float(2 * np.mean((x - x.mean()) * (y - y.mean())) / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    for k in ("emobank", "test_predictions", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.emobank).dropna(subset=["text"])
    tr, dv, te = (d[d.split == s] for s in ("train", "dev", "test"))
    model = pd.read_csv(a.test_predictions).set_index("id").loc[te.id]
    assert (model.text.values == te.text.values).all(), "the two files hold different test sentences"
    word = lambda: TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    char = lambda: TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3)
    sets = {"words": word, "words and characters": lambda: make_union(word(), char())}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(te), len(te)) for _ in range(10000)]
    out = {"data": "EmoBank official split", "sentences": {"train": len(tr), "dev": len(dv), "test": len(te)}, "test_ccc": {}}
    for k, name in DIMS.items():
        mu, sd = tr[k].mean(), tr[k].std()
        best = None
        for s, make in sets.items():
            for alpha in np.logspace(-2, 3, 11):
                m = make_pipeline(make(), Ridge(alpha)).fit(tr.text, (tr[k] - mu) / sd)
                q = ccc(m.predict(dv.text), ((dv[k] - mu) / sd).to_numpy())
                if best is None or q > best[0]:
                    best = (q, s, float(alpha), m)
        y = ((te[k] - mu) / sd).to_numpy()
        b, t = best[3].predict(te.text), model["pred_z_" + name].to_numpy()
        bb, bt = (np.array([ccc(p[i], y[i]) for i in draws]) for p in (b, t))
        ci = lambda v: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]
        out["test_ccc"][name] = {"fine_tuned": round(ccc(t, y), 3), "fine_tuned_ci95": ci(bt), "baseline": round(ccc(b, y), 3), "baseline_ci95": ci(bb),
                                 "gain": round(ccc(t, y) - ccc(b, y), 3), "gain_ci95": ci(bt - bb), "baseline_features": best[1], "baseline_penalty": round(best[2], 4), "baseline_dev": round(best[0], 3)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
