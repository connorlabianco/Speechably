"""
Which way of reading the voice finds a built-in mismatch between voice tone and word tone?

  python compare_heads.py --features <folder from crema_asis_features.py> --out ../../reports/voice_head.json

Data: CREMA-ASIS, synthetic voices that say positive, neutral and negative sentences in happy, neutral, angry, disgusted and
sad styles, so tone and words vary separately. Its own split: 63 speakers to fit, 14 to choose, 14 to test.
Built-in mismatch: happy style with negative words, or an angry, disgusted or sad style with positive words. Match: the reverse.
The four combinations count equally, so the words alone score 0.5. Methods and the measure were written down before fitting.
The method is chosen on the 14 development speakers: the simplest one within 0.01 of the best.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
from measures import auroc, equal_cells, interval  # noqa: E402

DIMS, UNHAPPY, DRAWS = ["valence", "arousal", "dominance"], ["angry", "disgust", "sad"], 2000
CONFIG = json.load(open(os.path.join(HERE, "..", "..", "backend", "fusion_config.json")))
PREVIOUS = "Version 2, as shipped"
CLIPS = "word error rate of 0.2 or less and at least 4 words"


def load(folder, split):
    m = pd.read_parquet(f"{folder}/{split}.parquet")
    x = np.load(f"{folder}/{split}_fast_pooled.npy", mmap_mode="r")
    keep = ((m.wer <= .2) & (m.output_text.str.split().str.len() >= 4)).to_numpy()
    m, x = m[keep].reset_index(drop=True), np.asarray(x[keep], np.float32)
    return {"m": m, "inner": x, "voice": np.clip(m[["fast_" + d for d in DIMS]].to_numpy(float), 0, 1),
            "words": m[[f"asr_{d}_z" for d in DIMS]].to_numpy(float)}


def crossed(m):
    """Clips where both sides have a direction, and the direction of each."""
    q = ((m.acoustic != "neutral") & (m.semantic != "neutral")).to_numpy()
    return q, (m.acoustic == "happy").to_numpy(), (m.semantic == "positive").to_numpy()


def fit(x, y, w, C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x, y, logisticregression__sample_weight=w)


def opposite(voice, words):
    return voice * (1 - words) + (1 - voice) * words


def products(d):
    v, t = d["voice"], d["words"]
    return np.c_[v, t, (v[:, :, None] * t[:, None, :]).reshape(len(v), -1)]


def version_2(d):
    """The rule version 2 shipped (backend/fusion_config.json, backend/services/fusion.py)."""
    def side(x, c):
        return 1 / (1 + np.exp(-(c["intercept"] + x @ np.array([c["coef"][k] for k in DIMS]))))
    s = CONFIG["spread"]
    return side(d["voice"], CONFIG["polarity_voice"]), side((np.clip(.5 + s * d["words"], 0, 1) - .5) / s, CONFIG["polarity_words"])


def methods(tr):
    q, vp, wp = crossed(tr["m"])
    d = {"voice": tr["voice"][q], "words": tr["words"][q], "inner": tr["inner"][q]}
    vp, wp, style = vp[q], wp[q], tr["m"].acoustic.to_numpy()[q]
    # each voice and word combination counts the same, and each style the same inside it
    cell = pd.Series(list(zip(vp, wp)))
    full = pd.Series(list(zip(vp, wp, style)))
    w = 1 / full.map(full.value_counts()).to_numpy(float) / cell.map(full.groupby(cell.values).nunique()).to_numpy(float)
    w /= w.mean()
    words = fit(d["words"], wp, w)
    pw = lambda e: words.predict_proba(e["words"])[:, 1]  # noqa: E731
    out = {"Words alone": lambda e: (pw(e), None), "Clip length alone": lambda e: (e["m"].dur.to_numpy(float), None)}
    pv = fit(d["voice"], vp, w)
    out["Voice alone"] = lambda e: (1 - pv.predict_proba(e["voice"])[:, 1], None)

    def pair(p):
        return lambda e: (opposite(p(e), pw(e)), p(e))
    out[PREVIOUS] = lambda e: (opposite(*version_2(e)), version_2(e)[0])
    out["Final voice scores, refitted"] = pair(lambda e: pv.predict_proba(e["voice"])[:, 1])
    both = fit(np.c_[d["voice"], d["words"]], vp, w)
    out["Final voice scores, corrected for the words"] = pair(lambda e: both.predict_proba(np.c_[e["voice"], e["words"]])[:, 1])
    usual = LinearRegression().fit(tr["words"], tr["voice"][:, 0])
    sd = (tr["voice"][:, 0] - usual.predict(tr["words"])).std()
    gap = lambda e: (e["voice"][:, 0] - usual.predict(e["words"])) / sd  # noqa: E731
    out["How unusual the voice is for these words"] = lambda e: (-(2 * pw(e) - 1) * gap(e), gap(e))
    direct = fit(products(d), vp != wp, w)
    out["One classifier on voice, words and their products"] = lambda e: (direct.predict_proba(products(e))[:, 1], None)
    for C in (1e-4, 1e-3, 1e-2):
        head = fit(d["inner"], vp, w, C)
        out[f"Classifier on the voice model's inner features, C={C:g}"] = pair(lambda e, head=head: head.predict_proba(e["inner"])[:, 1])
    return out


def evaluate(d, score, reference):
    m = d["m"]
    q, vp, wp = crossed(m)
    y, w = (vp != wp)[q], equal_cells(vp[q], wp[q])
    who, at = np.unique(m.ActorID.to_numpy()[q], return_inverse=True)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[at] for _ in range(DRAWS)]
    got = {k: f(d) for k, f in score.items()}
    boot = {k: np.array([auroc(s[q], y, w * b) for b in draws]) for k, (s, _) in got.items()}
    out = {}
    for k, (s, voice) in got.items():
        r = {"auroc": auroc(s[q], y, w), "ci95": interval(boot[k])}
        r["gain"], r["gain_ci95"] = r["auroc"] - auroc(got[reference][0][q], y, w), interval(boot[k] - boot[reference])
        if voice is not None:
            # with the style held fixed, does the voice reading still tell positive from negative words? 0.5: no
            r["reads_the_words_auroc"] = float(np.mean([auroc(voice[i], wp[i]) for e in ["happy", "neutral", *UNHAPPY]
                                                        for i in [((m.acoustic == e) & (m.semantic != "neutral")).to_numpy()]]))
        out[k] = {a: [round(z, 3) for z in b] if isinstance(b, list) else round(b, 3) for a, b in r.items()}
    return out, {"clips": int(q.sum()), "speakers": len(who), "mismatches": int(y.sum()), "matches": int((~y).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, dev, test = (load(a.features, k) for k in ("train", "val", "test"))
    people = [set(d["m"].ActorID) for d in (tr, dev, test)]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2]), "a speaker is in two parts"
    score = methods(tr)
    on_dev, n_dev = evaluate(dev, score, PREVIOUS)
    fair = [k for k in score if k not in ("Words alone", "Clip length alone", "Voice alone", PREVIOUS)]
    top = max(on_dev[k]["auroc"] for k in fair)
    chosen = next(k for k in fair if on_dev[k]["auroc"] >= top - .01)
    on_test, n_test = evaluate(test, score, PREVIOUS)
    out = {"data": "CREMA-ASIS, synthetic voices", "labels": "the style and the sentence tone each clip was made with", "clips_used": CLIPS,
           "speakers_fitted": len(people[0]), "development": n_dev, "test": n_test, "chosen_on_development": chosen,
           "development_auroc": {k: v["auroc"] for k, v in on_dev.items()}, "test_results": on_test, "shipped_choice": on_test[chosen]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
