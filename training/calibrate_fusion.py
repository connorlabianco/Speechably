"""
Calibrate the voice-vs-words fusion (backend/services/fusion.py) on real data.

The defaults in FusionConfig are rough placeholders. Two things should be
fitted to your actual model and users:

  1. Acoustic calibration: the voice model's typical output mean and spread.
     This maps raw scores onto the same 0-1 scale (0.5 = neutral) that the
     text ratings use.
  2. The incongruence mixture: a two-component Gaussian mixture over
     voice-words distances (congruent vs incongruent), fitted without labels
     as in Jing & Laban (2026). With human labels, the decision threshold is
     also tuned and AUROC is reported.

Step A - collect utterances (one of):
  # run the real pipeline over a folder of recordings (needs a Gemini key)
  GEMINI_API_KEY=... python calibrate_fusion.py dump --audio_dir data/talks --out data/utts.jsonl
  # or reuse analyses already stored by the app
  python calibrate_fusion.py dump --sqlite ../backend/speech_analysis.db --out data/utts.jsonl

Step B - fit:
  python calibrate_fusion.py fit --utts data/utts.jsonl [--labels data/incongruence_labels.csv] \
      --out fusion_config.json

  labels CSV columns: file, start, incongruent (0/1), with start in seconds as in utts.jsonl.
  `dump` writes a labels_template.csv next to --out that you can fill in.

Step C - deploy: copy fusion_config.json into the Space and set
  FUSION_CONFIG_PATH=/app/backend/fusion_config.json
"""
import argparse
import dataclasses
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services.fusion import DIMS, FusionConfig, calibrate_voice, p_incongruent  # noqa: E402


# ----------------------------------------------------------------- dump
def dump(a):
    rows = []
    if a.sqlite:
        import sqlite3
        con = sqlite3.connect(a.sqlite)
        for aid, fname, affect in con.execute("SELECT id, filename, affect FROM analysis WHERE affect IS NOT NULL"):
            for u in (json.loads(affect).get("utterances") or []):
                if u.get("voice_raw"):
                    rows.append(dict(_slim(u), file=f"{aid}:{fname}"))
    else:
        from services.pipeline import analyze_upload
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("set GEMINI_API_KEY")
        files = sorted(f for f in glob.glob(os.path.join(a.audio_dir, "**", "*"), recursive=True)
                       if f.lower().endswith((".wav", ".mp3", ".m4a", ".mp4", ".mov", ".webm")))
        for f in files:
            print("analysing", f, flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    res = analyze_upload(f, tmp, key)
                except Exception as e:  # noqa: BLE001
                    print("  failed:", e)
                    continue
            for u in res["affect"]["utterances"]:
                rows.append(dict(_slim(u), file=os.path.relpath(f, a.audio_dir)))
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmpl = os.path.join(os.path.dirname(os.path.abspath(a.out)), "labels_template.csv")
    with open(tmpl, "w") as fh:
        fh.write("file,start,text,incongruent\n")
        for r in rows:
            if r.get("words"):
                text = (r.get("text") or "").replace('"', "'")
                fh.write(f"\"{r['file']}\",{r['start']},\"{text}\",\n")
    print(f"wrote {len(rows)} utterances -> {a.out}\nlabel template -> {tmpl}")


def _slim(u):
    keep = ("start", "end", "text", "n_words", "voice_raw", "words", "prosody")
    return {k: u.get(k) for k in keep}


# ------------------------------------------------------------------ fit
def em_gmm_1d(x, iters=200):
    """Two-component 1-D Gaussian mixture. Returns (mu_lo, sd_lo), (mu_hi, sd_hi), weight_hi."""
    x = np.asarray(x, float)
    mu = np.array([np.quantile(x, 0.3), np.quantile(x, 0.9)])
    sd = np.array([x.std() / 2 + 1e-3] * 2)
    w = np.array([0.75, 0.25])
    for _ in range(iters):
        pdf = np.stack([w[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2) / sd[k] for k in range(2)])
        r = pdf / (pdf.sum(0) + 1e-12)
        nk = r.sum(1) + 1e-9
        mu = (r * x).sum(1) / nk
        sd = np.sqrt((r * (x - mu[:, None]) ** 2).sum(1) / nk) + 1e-3
        w = nk / nk.sum()
    lo, hi = np.argsort(mu)
    return (float(mu[lo]), float(sd[lo])), (float(mu[hi]), float(sd[hi])), float(w[hi])


def auroc(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def fit(a):
    utts = [json.loads(l) for l in open(a.utts)]
    voiced = [u for u in utts if u.get("voice_raw")]
    if len(voiced) < 50:
        print(f"warning: only {len(voiced)} voiced utterances; aim for 500+ from 20+ speakers")
    cfg = FusionConfig()
    for d in DIMS:
        v = np.array([u["voice_raw"][d] for u in voiced])
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)) * 1.4826)
        cfg.acoustic_mean[d] = round(med, 4)
        cfg.acoustic_std[d] = round(max(mad, 0.02), 4)

    both = [u for u in voiced if u.get("words") and (u.get("words") or {}).get("lexical_intensity", 0) >= a.min_intensity]
    dists = []
    for u in both:
        cal = calibrate_voice(u["voice_raw"], cfg)
        wsum = sum(cfg.dist_weights.values())
        dists.append(np.sqrt(sum(cfg.dist_weights[d] * (cal[d] - u["words"][d]) ** 2 for d in DIMS) / wsum))
    dists = np.array(dists)
    if len(dists) >= 30:
        lo, hi, w_hi = em_gmm_1d(dists)
        cfg.gmm_congruent, cfg.gmm_incongruent = (round(lo[0], 4), round(lo[1], 4)), (round(hi[0], 4), round(hi[1], 4))
        cfg.prior_incongruent = round(min(max(w_hi, 0.05), 0.5), 3)
    print(f"distances: n={len(dists)} median={np.median(dists) if len(dists) else float('nan'):.3f}")
    print(f"GMM congruent={cfg.gmm_congruent} incongruent={cfg.gmm_incongruent} prior={cfg.prior_incongruent}")

    if a.labels:
        import csv
        lab = {}
        for r in csv.DictReader(open(a.labels)):
            if r.get("incongruent", "").strip() in ("0", "1"):
                lab[(r["file"], round(float(r["start"]), 2))] = int(r["incongruent"])
        scores, ys = [], []
        for u, dist in zip(both, dists):
            k = (u.get("file"), round(float(u["start"]), 2))
            if k in lab:
                scores.append(p_incongruent(float(dist), cfg))
                ys.append(lab[k])
        if scores:
            scores, ys = np.array(scores), np.array(ys)
            best_t, best_f1 = cfg.p_threshold, -1
            for t in np.linspace(0.2, 0.9, 29):
                pred = scores >= t
                tp, fp, fn = (pred & (ys == 1)).sum(), (pred & (ys == 0)).sum(), (~pred & (ys == 1)).sum()
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best_f1:
                    best_t, best_f1 = float(t), float(f1)
            cfg.p_threshold = round(best_t, 3)
            print(f"labelled n={len(ys)} positives={int(ys.sum())} AUROC={auroc(scores, ys):.3f} "
                  f"best threshold={best_t:.2f} F1={best_f1:.3f}")
        else:
            print("no labels matched utterances (check file/start columns)")

    out = dataclasses.asdict(cfg)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--audio_dir")
    d.add_argument("--sqlite")
    d.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--utts", required=True)
    f.add_argument("--labels")
    f.add_argument("--min_intensity", type=float, default=0.3,
                   help="only fit the mixture on lexically emotional utterances")
    f.add_argument("--out", default="fusion_config.json")
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else fit(a)


if __name__ == "__main__":
    main()
