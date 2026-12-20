"""
Held-out parity of the exported models against the PyTorch predictions the shipped app was
calibrated on. Nothing is refitted: the shipped backend/fusion_config.json is used as is.

  voice: CREMA-D test speakers (eval/cremad_voice_preds.csv holds the PyTorch scores)
  text:  EmoBank test split (runs/text-vad-roberta/test_predictions.csv holds the PyTorch z)
  fusion: the 6,340 held-out voice x sentence pairs of eval/incongruence/pairs_test.csv,
          re-scored with each variant's voice and text outputs through the app's fuse_utterances.

  python parity_eval.py --root . --voice-preds export/voice/preds --text-preds export/text --out export/parity
"""
import argparse
import dataclasses
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
from services import fusion as F  # noqa: E402
import eval_voice_cremad as EV  # noqa: E402
import bench_incongruence as BI  # noqa: E402

DIMS = list(F.DIMS)


def ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def agree(pred, ref, scale=1.0):
    d = (np.asarray(pred) - np.asarray(ref)) * scale
    out = {"max_abs": float(np.abs(d).max()), "mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d ** 2).mean()))}
    return out


def per_dim(pred, ref, cols_p, cols_r, scale=1.0):
    r = {"overall": agree(pred[cols_p].values, ref[cols_r].values, scale)}
    for cp, cr, d in zip(cols_p, cols_r, DIMS):
        r[d] = {**agree(pred[cp].values, ref[cr].values, scale),
                "pearson": float(np.corrcoef(pred[cp], ref[cr])[0, 1]), "ccc": ccc(pred[cp], ref[cr])}
    return r


def voice_aurocs(df):
    df = df[df.voice_vote_unique.astype(bool) & (df.split == "test")]
    out = {}
    for dim in EV.CONTRASTS:
        s, y, _ = EV.contrast_frame(df, dim)
        out[dim] = EV.auroc(s, y)
    return out


def fuse_pairs(pairs, cfg):
    stat, conf, pinc, pfull, rw = [], [], [], [], []
    for r in pairs.itertuples():
        words = {d: getattr(r, f"w_{d}") for d in DIMS}
        voice = {d: getattr(r, f"raw_{d}") for d in DIMS}
        u = {"start": 0.0, "end": float(r.dur), "n_words": int(r.n_words), "text": r.text,
             "voice_raw": voice,
             "words": {**words, "confidence": 0.85, "lexical_intensity": r.lex, "sarcasm_possible": False},
             "prosody": {"speech_ratio": 1.0, "snr_db": 30.0, "clipping": 0.0}}
        o = F.fuse_utterances([u], cfg)[0]
        stat.append(o["status"]); conf.append((o["conflict"] or {}).get("type"))
        pinc.append(o["p_incongruent"]); pfull.append(F.polarity_p(voice, words, cfg)); rw.append(o["words_reliability"])
    return pd.DataFrame({"status": stat, "conflict": conf, "p_inc": pinc, "p_full": pfull, "r_w": rw})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default=os.path.join(HERE, ".."))
    ap.add_argument("--voice-preds", required=True, help="folder of <variant>_<shard>.csv")
    ap.add_argument("--text-preds", required=True, help="folder with preds_test_<variant>.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = F.FusionConfig.from_dict(json.load(open(os.path.join(a.repo, "backend", "fusion_config.json"))))
    assert cfg.method == "polarity"
    vref = pd.read_csv(os.path.join(a.root, "eval", "cremad_voice_preds.csv"))
    tref = pd.read_csv(os.path.join(a.root, "runs", "text-vad-roberta", "test_predictions.csv"))
    pairs = pd.read_csv(os.path.join(a.root, "eval", "incongruence", "pairs_test.csv"))
    tgold = pd.read_csv(os.path.join(a.root, "data", "emobank", "emobank.csv"))
    meta = json.load(open(os.path.join(a.root, "runs", "text-vad-roberta", "speechably_text_vad.json")))
    scale = meta["scale"] if "scale" in meta else meta
    rep = {"fusion_config": "backend/fusion_config.json (shipped, not refitted)", "voice": {}, "text": {}, "fusion": {}}

    # ---- voice
    vvars = {}
    for f in sorted(glob.glob(os.path.join(a.voice_preds, "*_[0-9]*.csv"))):
        vvars.setdefault(os.path.basename(f).rsplit("_", 1)[0], []).append(f)
    vtest = vref[vref.split == "test"]
    rep["voice"]["pytorch"] = {"auroc": voice_aurocs(vref), "n_clips": int(len(vtest))}
    vpred = {"pytorch": vref.set_index("file")[[f"raw_{d}" for d in DIMS]]}
    for name, files in vvars.items():
        p = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("file").set_index("file")
        m = vtest.set_index("file").join(p[[f"raw_{d}" for d in DIMS]], rsuffix="_x", how="inner")
        assert len(m) == len(vtest), (name, len(m), len(vtest))
        cols_x = [f"raw_{d}_x" for d in DIMS]
        aur = voice_aurocs(m.reset_index().drop(columns=[f"raw_{d}" for d in DIMS])
                           .rename(columns={c: c[:-2] for c in cols_x}))
        rep["voice"][name] = {"vs_pytorch": per_dim(m, m, cols_x, [f"raw_{d}" for d in DIMS]),
                              "auroc": aur, "auroc_delta": {d: aur[d] - rep["voice"]["pytorch"]["auroc"][d] for d in aur},
                              "sec_per_clip_mean": float(p.seconds.mean()), "n_clips": int(len(m))}
        vpred[name] = p[[f"raw_{d}" for d in DIMS]]
        print("voice", name, json.dumps({d: round(v, 4) for d, v in aur.items()}),
              "max|d|", round(rep["voice"][name]["vs_pytorch"]["overall"]["max_abs"], 4), flush=True)

    # ---- text (z units; app score units are z * 0.18)
    gold = tgold.set_index("id")
    tpred = {"pytorch": tref.set_index("id")[[f"pred_z_{d}" for d in DIMS]].rename(columns=lambda c: c.replace("pred_", ""))}
    for f in sorted(glob.glob(os.path.join(a.text_preds, "preds_test_*.csv"))):
        name = os.path.basename(f)[len("preds_test_"):-4]
        p = pd.read_csv(f).set_index("id")
        if name == "pytorch":
            p = p.rename(columns=lambda c: c.replace("pt_", ""))
            name = "pytorch_cpu_recomputed"
        m = tref.set_index("id").join(p, how="inner")
        assert len(m) == len(tref), (name, len(m))
        r = {"vs_pytorch_z": per_dim(m, m, [f"z_{d}" for d in DIMS], [f"pred_z_{d}" for d in DIMS]),
             "max_abs_app_score": float(np.abs((m[[f"z_{d}" for d in DIMS]].values -
                                                m[[f"pred_z_{d}" for d in DIMS]].values) * 0.18).max())}
        g = gold.loc[m.index]
        gz = {d: ((g[d[0].upper()].values - 1) / 4 - scale[d]["mean01"]) / scale[d]["std01"] for d in DIMS}
        r["ccc_vs_gold"] = {d: ccc(m[f"z_{d}"], gz[d]) for d in DIMS}
        r["ccc_vs_gold_pytorch"] = {d: ccc(m[f"pred_z_{d}"], gz[d]) for d in DIMS}
        rep["text"][name] = r
        if name != "pytorch_cpu_recomputed":
            tpred[name] = p[[f"z_{d}" for d in DIMS]]
        print("text", name, "max|dz|", round(r["vs_pytorch_z"]["overall"]["max_abs"], 4),
              "CCC", {d: round(v, 3) for d, v in r["ccc_vs_gold"].items()}, flush=True)

    # ---- fusion, end to end on the held-out pairs
    y = pairs.label.values
    base = fuse_pairs(pairs, cfg)
    assert (base.status.values == pairs.app_status.values).all(), "PyTorch pairs do not reproduce the shipped app status"
    rows = []
    for vn, vp in vpred.items():
        for tn, tp in tpred.items():
            d = pairs.copy()
            if vn != "pytorch":
                d[[f"raw_{k}" for k in DIMS]] = vp.loc[d.file, [f"raw_{k}" for k in DIMS]].values
            if tn != "pytorch":
                z = tp.loc[d.sent_id, [f"z_{k}" for k in DIMS]].values
                d[[f"w_{k}" for k in DIMS]] = np.clip(0.5 + 0.18 * z, 0, 1)
                d["lex"] = np.clip(np.maximum(np.abs(z[:, 0]), np.abs(z[:, 1])) / 2.0, 0, 1)
            o = fuse_pairs(d, cfg)
            flagged = (o.status == "incongruent").values
            r = {"voice": vn, "text": tn, "contradiction_auroc": BI.auroc(o.p_full.values, y),
                 **{k: v for k, v in BI.prf(flagged, y).items()},
                 "status_agreement": float((o.status.values == base.status.values).mean()),
                 "conflict_type_agreement_on_flagged": float((o.conflict.values[flagged & (base.status.values == "incongruent")] ==
                                                              base.conflict.values[flagged & (base.status.values == "incongruent")]).mean())
                 if (flagged & (base.status.values == "incongruent")).any() else None,
                 "p_incongruent_max_abs_change": float(np.abs(o.p_inc.values - base.p_inc.values).max()),
                 "p_incongruent_mae": float(np.abs(o.p_inc.values - base.p_inc.values).mean()),
                 "words_reliability_max_abs_change": float(np.abs(o.r_w.values - base.r_w.values).max()),
                 "status_counts": o.status.value_counts().to_dict()}
            rows.append(r)
            print(f"fusion voice={vn:14s} text={tn:16s} AUROC {r['contradiction_auroc']:.4f}  P {r['precision']:.3f}"
                  f"  R {r['recall']:.3f}  F1 {r['f1']:.3f}  status agree {r['status_agreement']:.4f}", flush=True)
    rep["fusion"] = rows
    json.dump(rep, open(os.path.join(a.out, "parity_report.json"), "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
