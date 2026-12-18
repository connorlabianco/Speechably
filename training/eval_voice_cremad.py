"""
How well does the voice channel hear what listeners hear? (CREMA-D, held-out speakers)

Ground truth is CREMA-D's *audio-only* crowd vote (VoiceVote), not the emotion
the actor was asked to play: the app claims to measure what a listener hears
in the voice. Only clips whose audio-only vote was unanimous enough to give a
single label are used.

CREMA-D has categories, not continuous VAD ratings, so CCC cannot be computed
here (that needs MSP-Podcast or your own rated set; see FINETUNING.md).
Instead each dimension is tested on the contrast it should get right:

  arousal   high {anger, fear, happy} vs low {sad, neutral}         AUROC
  valence   positive {happy} vs negative {anger, disgust, fear, sad}  AUROC
  dominance assertive {anger} vs submissive {fear, sad}             AUROC
  arousal   vs perceived intensity (VoiceLevel) within each emotion  Spearman

Everything is reported on the 70% "test" speakers, with 95% CIs from a speaker
(cluster) bootstrap, plus the per-speaker spread and a split by speaker sex.

  python eval_voice_cremad.py --preds eval/cremad_voice_preds.csv --out eval/voice
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONTRASTS = {
    "arousal": ("raw_arousal", {"A", "F", "H"}, {"S", "N"}),
    "valence": ("raw_valence", {"H"}, {"A", "D", "F", "S"}),
    "dominance": ("raw_dominance", {"A"}, {"F", "S"}),
}


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def contrast_frame(df, dim):
    col, hi, lo = CONTRASTS[dim]
    d = df[df.voice_vote.isin(hi | lo)]
    return d[col].values, d.voice_vote.isin(hi).astype(int).values, d.speaker.values


def boot_ci(df, fn, reps, seed=0):
    rng = np.random.default_rng(seed)
    spk = df.speaker.unique(); groups = {s: g for s, g in df.groupby("speaker")}
    vals = [fn(pd.concat([groups[s] for s in rng.choice(spk, len(spk))], ignore_index=True)) for _ in range(reps)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.preds)
    df = df[df.voice_vote_unique.astype(bool)]
    test = df[df.split == "test"].copy()
    rep = {"n_clips_test": int(len(test)), "n_speakers_test": int(test.speaker.nunique()),
           "model": str(df.model.iloc[0]), "revision": str(df.model_revision.iloc[0]),
           "label_source": "CREMA-D audio-only crowd vote (VoiceVote), unanimous-label clips",
           "dimensions": {}}
    for dim in CONTRASTS:
        s, y, _ = contrast_frame(test, dim)
        per = []
        for spk, g in test.groupby("speaker"):
            ss, yy, _ = contrast_frame(g, dim)
            if yy.sum() >= 2 and (1 - yy).sum() >= 2:
                per.append(auroc(ss, yy))
        by_sex = {}
        for sex, g in test.groupby("Sex"):
            ss, yy, _ = contrast_frame(g, dim)
            by_sex[str(sex)] = auroc(ss, yy)
        rep["dimensions"][dim] = {
            "contrast": f"{sorted(CONTRASTS[dim][1])} vs {sorted(CONTRASTS[dim][2])}",
            "auroc": auroc(s, y),
            "auroc_ci95": boot_ci(test, lambda d, dim=dim: auroc(*contrast_frame(d, dim)[:2]), a.reps),
            "n": int(len(y)),
            "per_speaker_auroc": {"median": float(np.median(per)), "p10": float(np.percentile(per, 10)),
                                  "min": float(np.min(per)), "n_speakers": len(per)},
            "by_sex": by_sex}
    # arousal tracks perceived intensity within an emotion?
    rho = {}
    for emo, g in test.groupby("voice_vote"):
        g = g.dropna(subset=["voice_level"])
        if emo != "N" and len(g) > 30:
            rho[emo] = float(spearmanr(g.raw_arousal, g.voice_level).correlation)
    rep["arousal_vs_perceived_intensity_spearman"] = rho
    # per-emotion centroids (raw model scale) for the figure / calibration
    rep["centroids"] = test.groupby("voice_vote")[["raw_valence", "raw_arousal", "raw_dominance"]].mean().round(4).to_dict(orient="index")
    with open(os.path.join(a.out, "voice_metrics.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: {"auroc": round(v["auroc"], 3), "ci": [round(x, 3) for x in v["auroc_ci95"]],
                          "per_spk_median": round(v["per_speaker_auroc"]["median"], 3),
                          "per_spk_p10": round(v["per_speaker_auroc"]["p10"], 3)}
                      for k, v in rep["dimensions"].items()}, indent=1))
    print("intensity rho:", {k: round(v, 3) for k, v in rho.items()})


if __name__ == "__main__":
    main()
