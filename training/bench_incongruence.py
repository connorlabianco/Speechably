"""
Benchmark: does the app catch voice-vs-words contradictions?

There is no public corpus of natural speech labelled for tone-word
contradiction, so this builds a controlled one in the spirit of CREMA-ASIS
(Chen et al. 2026): pair real emotional *audio* with real emotional *text*
and know the answer by construction.

  voice: CREMA-D clips whose audio-only crowd vote (VoiceVote) is unanimous and
         equals the acted emotion. Polarity: happy = positive; anger, disgust,
         fear, sadness = negative. Neutral clips are excluded.
  words: EmoBank sentences in the top / bottom 15% of gold valence for their
         split, rated by the text model from finetune_text_vad.py, which was
         trained on EmoBank *train* only.
  label: 1 if the polarities differ (e.g. happy voice + "my dog died"), else 0.

The voice model hears only the audio and the text model reads only the text,
so pairing a clip with a sentence the actor did not say is a fair test of the
*fusion* step: the channels are independent by design, exactly as in the app.
It is not a test of natural sarcasm. Say so whenever you quote it.

Split discipline:
  calib = 30% of CREMA-D actors x EmoBank dev sentences -> every fitted number
  test  = the other 70% of actors x EmoBank test sentences -> reported only
No actor and no sentence is in both. The test set never picks a threshold.

  python bench_incongruence.py --voice eval/cremad_voice_preds.csv \
      --text_dev runs/text-vad/dev_predictions.csv --text_test runs/text-vad/test_predictions.csv \
      --out eval/incongruence
Writes metrics.json, pairs_test.csv (scores per method) and fusion_config.json
(the fitted residual model, ready for FUSION_CONFIG_PATH).
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services import fusion as F  # noqa: E402

DIMS = list(F.DIMS)                      # valence, arousal, dominance
POL = {"H": 1, "A": -1, "D": -1, "F": -1, "S": -1}
SPREAD = 0.18


# ------------------------------------------------------------ data
def load_voice(path):
    v = pd.read_csv(path)
    keep = v.voice_vote_unique.astype(bool) & (v.voice_vote == v.intended) & v.intended.isin(POL)
    v = v[keep].copy()
    v["v_pol"] = v.intended.map(POL)
    return v


def load_text(path, q=0.15):
    t = pd.read_csv(path)
    lo, hi = t.V.quantile(q), t.V.quantile(1 - q)
    t = t[(t.V <= lo) | (t.V >= hi)].copy()
    t["t_pol"] = np.where(t.V >= hi, 1, -1)
    for d in DIMS:
        t[f"w_{d}"] = np.clip(0.5 + SPREAD * t[f"pred_z_{d}"], 0, 1)
    t["lex"] = np.clip(np.maximum(t.pred_z_valence.abs(), t.pred_z_arousal.abs()) / 2.0, 0, 1)
    t["n_words"] = t.text.astype(str).str.split().str.len()
    return t


def make_pairs(voice, text, k_per_pol, seed):
    rng = np.random.default_rng(seed)
    pos, neg = text[text.t_pol == 1], text[text.t_pol == -1]
    rows = []
    for r in voice.itertuples():
        for pool in (pos, neg):
            for j in rng.choice(len(pool), size=k_per_pol, replace=False):
                s = pool.iloc[j]
                rows.append({"file": r.file, "speaker": r.speaker, "intended": r.intended, "dur": r.dur,
                             **{f"raw_{d}": getattr(r, f"raw_{d}") for d in DIMS},
                             "sent_id": s.id, "text": s.text, "n_words": int(s.n_words), "lex": s.lex,
                             **{f"w_{d}": s[f"w_{d}"] for d in DIMS},
                             "v_pol": r.v_pol, "t_pol": s.t_pol, "label": int(r.v_pol != s.t_pol)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ metrics
def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks); ranks = (sums / cnt)[inv]
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(s, y):
    o = np.argsort(-np.asarray(s)); y = np.asarray(y)[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins) if lo < 1 - 1 / bins else (p >= lo)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def prf(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, int)
    tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    tnr = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    return {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9)),
            "balanced_accuracy": float((r + tnr) / 2), "flag_rate": float(pred.mean())}


def best_threshold(s, y):
    """Youden's J on the calib split (max TPR - FPR). Max-F1 is degenerate here: at 50%
    prevalence, flagging everything already scores F1 = 0.667."""
    s, y = np.asarray(s, float), np.asarray(y, int)
    best = (0.5, -1)
    for t in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97))):
        pred = s >= t
        j = pred[y == 1].mean() - pred[y == 0].mean()
        if j > best[1]:
            best = (float(t), j)
    return best[0]


def cluster_bootstrap(df, fn, reps=1000, seed=0):
    """Resample speakers (clusters) with replacement; fn(sub_df) -> float."""
    rng = np.random.default_rng(seed)
    spk = df.speaker.unique()
    groups = {s: g for s, g in df.groupby("speaker")}
    vals = []
    for _ in range(reps):
        pick = rng.choice(spk, size=len(spk), replace=True)
        vals.append(fn(pd.concat([groups[s] for s in pick], ignore_index=True)))
    return np.array(vals)


# ------------------------------------------------------------ methods
def calibrate_acoustic(calib_voice):
    cfg = F.FusionConfig()
    for d in DIMS:
        x = calib_voice[f"raw_{d}"].values
        med = float(np.median(x)); mad = float(np.median(np.abs(x - med)) * 1.4826)
        cfg.acoustic_mean[d], cfg.acoustic_std[d] = round(med, 4), round(max(mad, 0.02), 4)
    return cfg


def voice_cal(df, cfg):
    return np.column_stack([np.clip(0.5 + cfg.spread * (df[f"raw_{d}"] - cfg.acoustic_mean[d]) / cfg.acoustic_std[d],
                                    0, 1) for d in DIMS])


def words_eff(df):
    w = df[[f"w_{d}" for d in DIMS]].values
    shrink = np.minimum(1, df.n_words.values / 6.0) * 0.85
    return 0.5 + shrink[:, None] * (w - 0.5)


def v1_scores(df, cfg):
    vc = voice_cal(df, cfg); w = df[[f"w_{d}" for d in DIMS]].values
    wts = np.array([cfg.dist_weights[d] for d in DIMS])
    dist = np.sqrt(((vc - w) ** 2 * wts).sum(1) / wts.sum())
    return np.array([F.p_incongruent(x, cfg) for x in dist]), dist


def fit_residual(cal_df, cfg):
    """OLS of calibrated voice on (effective words - 0.5), fitted on congruent calib pairs."""
    cong = cal_df[cal_df.label == 0]
    X = np.column_stack([np.ones(len(cong)), words_eff(cong) - 0.5])
    Y = voice_cal(cong, cfg)
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)              # (4, 3)
    resid = Y - X @ B
    cfg.resid_intercept = {d: round(float(B[0, k]), 4) for k, d in enumerate(DIMS)}
    cfg.resid_coef = [[round(float(B[1 + j, k]), 4) for j in range(3)] for k in range(3)]
    cfg.resid_sd = {d: round(float(resid[:, k].std()), 4) for k, d in enumerate(DIMS)}
    return cfg


def residual_z_all(df, cfg):
    v = voice_cal(df, cfg)
    exp = np.array([cfg.resid_intercept[d] for d in DIMS]) + (words_eff(df) - 0.5) @ np.asarray(cfg.resid_coef).T
    return (v - exp) / np.array([cfg.resid_sd[d] for d in DIMS])


def score_from_z(z, cfg):
    w = np.array([cfg.z_weights[d] for d in DIMS])
    return np.sqrt((w * z ** 2).sum(1))


def fit_platt(s, y):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e4).fit(s.reshape(-1, 1), y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def fit_z_weights(z, y):
    """Logistic regression on squared residuals; non-negative weights, valence normalised to 1."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(z ** 2, y)
    w = np.clip(lr.coef_[0], 0, None)
    w = w / (w.max() if w.max() > 0 else 1)
    return {d: round(float(w[k]), 4) for k, d in enumerate(DIMS)}


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True)
    ap.add_argument("--text_dev", required=True)
    ap.add_argument("--text_test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2, help="sentences per polarity per clip")
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    voice = load_voice(a.voice)
    cal = make_pairs(voice[voice.split == "calib"], load_text(a.text_dev), a.k, seed=1)
    tst = make_pairs(voice[voice.split == "test"], load_text(a.text_test), a.k, seed=2)
    info = {"calib_pairs": len(cal), "test_pairs": len(tst),
            "calib_speakers": int(cal.speaker.nunique()), "test_speakers": int(tst.speaker.nunique()),
            "test_positive_rate": float(tst.label.mean()),
            "voice_clips_test": int(tst.file.nunique()), "sentences_test": int(tst.sent_id.nunique())}

    methods = {}
    # M0: v1 exactly as shipped (placeholder calibration)
    cfg0 = F.FusionConfig(method="distance")
    methods["v1_shipped"] = {"cfg": cfg0, "p": lambda d: v1_scores(d, cfg0)[0], "thr": cfg0.p_threshold}

    # M1: v1 with its own calibration script's recipe (median/MAD + unsupervised GMM)
    cfg1 = calibrate_acoustic(voice[voice.split == "calib"]); cfg1.method = "distance"
    from calibrate_fusion import em_gmm_1d  # noqa: E402
    _, dcal = v1_scores(cal[cal.lex >= 0.3], cfg1)
    lo, hi, w_hi = em_gmm_1d(dcal)
    cfg1.gmm_congruent, cfg1.gmm_incongruent = lo, hi
    cfg1.prior_incongruent = min(max(w_hi, 0.05), 0.5)
    p1_cal = v1_scores(cal, cfg1)[0]
    methods["v1_calibrated"] = {"cfg": cfg1, "p": lambda d: v1_scores(d, cfg1)[0],
                                "thr": best_threshold(p1_cal, cal.label.values)}

    # M2: v2 residual model, default weights, Platt-calibrated
    cfg2 = fit_residual(cal, calibrate_acoustic(voice[voice.split == "calib"]))
    s2 = score_from_z(residual_z_all(cal, cfg2), cfg2)
    cfg2.platt_a, cfg2.platt_b = fit_platt(s2, cal.label.values)
    p2 = lambda d, c=cfg2: 1 / (1 + np.exp(-(c.platt_a + c.platt_b * score_from_z(residual_z_all(d, c), c))))  # noqa: E731
    methods["v2_residual"] = {"cfg": cfg2, "p": p2, "thr": best_threshold(p2(cal), cal.label.values)}

    # M3: v2 with dimension weights learned on calib
    cfg3 = dataclasses.replace(cfg2)
    cfg3.z_weights = fit_z_weights(residual_z_all(cal, cfg3), cal.label.values)
    s3 = score_from_z(residual_z_all(cal, cfg3), cfg3)
    cfg3.platt_a, cfg3.platt_b = fit_platt(s3, cal.label.values)
    p3 = lambda d, c=cfg3: 1 / (1 + np.exp(-(c.platt_a + c.platt_b * score_from_z(residual_z_all(d, c), c))))  # noqa: E731
    methods["v2_residual_learned_weights"] = {"cfg": cfg3, "p": p3, "thr": best_threshold(p3(cal), cal.label.values)}

    # M4: v2 polarity model. Each channel gets a calibrated P(positive) from a logistic
    # regression fitted on calib data only (voice: calib speakers' clips; words: EmoBank dev
    # extremes); the contradiction probability is P(the two polarities differ):
    #   p = p_v (1 - p_w) + (1 - p_v) p_w
    from sklearn.linear_model import LogisticRegression
    cv = voice[voice.split == "calib"]
    vlr = LogisticRegression(max_iter=1000).fit(cv[[f"raw_{d}" for d in DIMS]].values, (cv.v_pol > 0).astype(int))
    tdev = load_text(a.text_dev)
    tlr = LogisticRegression(max_iter=1000).fit(tdev[[f"pred_z_{d}" for d in DIMS]].values, (tdev.t_pol > 0).astype(int))
    zcols = {d: f"pred_z_{d}" for d in DIMS}

    def p_polarity(d):
        pv = vlr.predict_proba(d[[f"raw_{k}" for k in DIMS]].values)[:, 1]
        # the pairs carry words on the app's 0-1 scale; invert to the model's z for the text classifier
        wz = np.column_stack([(d[f"w_{k}"].values - 0.5) / SPREAD for k in DIMS])
        pw = tlr.predict_proba(wz)[:, 1]
        return pv * (1 - pw) + (1 - pv) * pw
    methods["v2_polarity"] = {"cfg": None, "p": p_polarity, "thr": best_threshold(p_polarity(cal), cal.label.values)}
    polarity_params = {"voice": {"intercept": float(vlr.intercept_[0]), "coef": dict(zip(DIMS, map(float, vlr.coef_[0]))),
                                 "input": "raw acoustic model output"},
                       "words": {"intercept": float(tlr.intercept_[0]), "coef": dict(zip(DIMS, map(float, tlr.coef_[0]))),
                                 "input": "text z = (words - 0.5) / 0.18"}}

    # Ablations of v2 (same fitted model, one piece removed)
    def abl_no_sd(d, c=cfg3):
        c2 = dataclasses.replace(c, resid_sd={k: 1.0 for k in DIMS})
        return score_from_z(residual_z_all(d, c2), c2)

    def abl_no_offset(d, c=cfg3):
        c2 = dataclasses.replace(c, resid_intercept={k: 0.5 for k in DIMS}, resid_coef=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        return score_from_z(residual_z_all(d, c2), c2)
    for name, fn in (("ablation_no_noise_scaling", abl_no_sd), ("ablation_no_rater_offset", abl_no_offset)):
        methods[name] = {"cfg": None, "p": fn, "thr": best_threshold(fn(cal), cal.label.values)}
    # Simple baseline: absolute valence gap between calibrated voice and words
    vgap = lambda d, c=cfg1: np.abs(voice_cal(d, c)[:, 0] - d.w_valence.values)  # noqa: E731
    methods["baseline_valence_gap"] = {"cfg": None, "p": vgap, "thr": best_threshold(vgap(cal), cal.label.values)}

    results = {}
    y = tst.label.values
    for name, m in methods.items():
        s = np.asarray(m["p"](tst), float)
        tst[f"score_{name}"] = s
        boot = cluster_bootstrap(tst.assign(_s=s), lambda d: auroc(d._s, d.label), reps=a.reps)
        r = {"auroc": auroc(s, y), "auroc_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
             "auprc": auprc(s, y), "threshold_from_calib": m["thr"], **prf(s >= m["thr"], y)}
        if name.startswith(("v1", "v2")) and "ablation" not in name:
            r["ece"] = ece(s, y)
        r["calib_auroc"] = auroc(np.asarray(m["p"](cal), float), cal.label.values)
        # per-speaker AUROC spread (one bad speaker can hide behind the mean)
        per = [auroc(g[f"score_{name}"], g.label) for _, g in tst.groupby("speaker") if g.label.nunique() == 2]
        r["per_speaker_auroc"] = {"median": float(np.median(per)), "p10": float(np.percentile(per, 10)),
                                  "min": float(np.min(per)), "n_speakers": len(per)}
        results[name] = r
        print(f"{name:30s} calib {r['calib_auroc']:.3f} | test AUROC {r['auroc']:.3f} "
              f"[{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]  bal.acc {r['balanced_accuracy']:.3f}  "
              f"flag {r['flag_rate']:.2f}", flush=True)

    # Paired comparison on the same test pairs, speakers resampled together
    def diff(d):
        return auroc(d.score_v2_residual_learned_weights, d.label) - auroc(d.score_v1_calibrated, d.label)
    bd = cluster_bootstrap(tst, diff, reps=a.reps, seed=5)
    results["paired_delta_auroc_v2learned_minus_v1cal"] = {
        "delta": float(diff(tst)), "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
        "p_one_sided": float((bd <= 0).mean())}

    # End-to-end check: the app's own fuse_utterances with the fitted config
    # The app ships the v2 variant with the best *calib* AUROC (never chosen on test).
    use_polarity = results["v2_polarity"]["calib_auroc"] >= results["v2_residual_learned_weights"]["calib_auroc"]
    best = "v2_polarity" if use_polarity else "v2_residual_learned_weights"
    cfg_app = dataclasses.replace(cfg3, method="polarity" if use_polarity else "residual",
                                  p_threshold=round(methods[best]["thr"], 4),
                                  polarity_voice={k: v for k, v in polarity_params["voice"].items() if k != "input"},
                                  polarity_words={k: v for k, v in polarity_params["words"].items() if k != "input"})
    print("app ships:", best)
    stat = []
    for r in tst.itertuples():
        u = {"start": 0.0, "end": float(r.dur), "n_words": int(r.n_words), "text": r.text,
             "voice_raw": {d: getattr(r, f"raw_{d}") for d in DIMS},
             "words": {**{d: getattr(r, f"w_{d}") for d in DIMS}, "confidence": 0.85,
                       "lexical_intensity": r.lex, "sarcasm_possible": False},
             "prosody": {"speech_ratio": 1.0, "snr_db": 30.0, "clipping": 0.0}}
        o = F.fuse_utterances([u], cfg_app)[0]
        stat.append((o["status"], (o["conflict"] or {}).get("type")))
    tst["app_status"] = [s for s, _ in stat]; tst["app_conflict"] = [c for _, c in stat]
    flagged = tst.app_status == "incongruent"
    results["app_end_to_end"] = {
        **prf(flagged.values, y),
        "status_by_label": {str(k): v for k, v in tst.groupby("label").app_status.value_counts(normalize=True)
                            .round(3).unstack(fill_value=0).to_dict(orient="index").items()},
        "conflict_types_on_true_positives": tst[flagged & (tst.label == 1)].app_conflict.value_counts().to_dict(),
        "note": "voice reliability inputs are clean-studio defaults; durations are real"}

    def diff2(d):
        return auroc(d.score_v2_polarity, d.label) - auroc(d.score_v1_shipped, d.label)
    bd2 = cluster_bootstrap(tst, diff2, reps=a.reps, seed=6)
    results["paired_delta_auroc_v2polarity_minus_v1shipped"] = {
        "delta": float(diff2(tst)), "ci95": [float(np.percentile(bd2, 2.5)), float(np.percentile(bd2, 97.5))],
        "p_one_sided": float((bd2 <= 0).mean())}
    print("polarity vs v1 shipped:", json.dumps(results["paired_delta_auroc_v2polarity_minus_v1shipped"]))
    out = {"info": info, "results": results, "polarity_model": polarity_params,
           "fitted_config_for_app": dataclasses.asdict(cfg_app)}
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    with open(os.path.join(a.out, "fusion_config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg_app), f, indent=2, default=float)
    tst.to_csv(os.path.join(a.out, "pairs_test.csv"), index=False)
    print(json.dumps(info), "\n", json.dumps(results["paired_delta_auroc_v2learned_minus_v1cal"]))


if __name__ == "__main__":
    main()
