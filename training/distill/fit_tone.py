"""
Fit the three-way tone model (unhappy, neutral, happy) that sits on the fast voice model, and the matching
one for the words. Two steps:

  python fit_tone.py features --table train.parquet --ckpt runs/voice-student/best.pt --base <wavlm-base-plus> --out train.npz
  python fit_tone.py fit --features train.npz --out runs/tone/head.npz --words-json words.json

train.parquet, one row per clip: audio (WAV or FLAC bytes), speaker, tone (-1, 0, 1), words (-1, 0, 1), share,
and the text model's z scores as z_valence, z_arousal, z_dominance. share is the weight of the clip's group:
  1     CREMA-ASIS training speakers (63 people; happy = 1, neutral = 0, angry, disgusted and sad = -1),
        at most 18 clips per speaker, tone and word direction
  0.5   6,000 of those clips passed through the WORLD vocoder unchanged, so its artefacts carry no meaning
  0.225 30 LibriSpeech readers, 60 clips each, as real neutral speech (15% of the rest)
Within a group every tone and word combination counts equally, so the model cannot use the words as a shortcut.

The voice reads the time average of three groups of middle layers. Three networks that differ only in their
random start are averaged. Settings were chosen on other speakers; see docs/BENCHMARKS.md.
"""
import argparse
import io
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

GROUPS = [(5, 6), (7, 8), (9, 10)]
SR, STEP = 16000, 1600
DIMS = ["valence", "arousal", "dominance"]


def read(b):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(b), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("f4")
    n = min(max(len(x) // STEP * STEP, SR // 2), 20 * SR)      # whole tenths of a second, 0.5 to 20 s
    return np.pad(x[:n], (0, n - len(x[:n])))


def features(a):
    from export_voice import load_original
    from train_student import Student
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Student(a.base, load_original())
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    m = m.eval().to(dev)
    d = pd.read_parquet(a.table)
    clips = [read(b) for b in d.audio]
    n = np.array([len(c) for c in clips])
    x = np.zeros((len(d), 768 * len(GROUPS)), "f4")
    with torch.no_grad():
        for length in np.unique(n):                             # equal lengths together, so nothing is padded
            idx = np.where(n == length)[0]
            size = max(1, int(200 * SR // length))
            for i in range(0, len(idx), size):
                j = idx[i:i + size]
                b = torch.from_numpy(np.stack([clips[k] for k in j])).to(dev)
                h = m.ssl((b - m.mean) / (m.std + 1e-6), output_hidden_states=True).hidden_states
                x[j] = torch.cat([sum(h[k].mean(1) for k in range(p, q + 1)) / (q - p + 1) for p, q in GROUPS], 1).cpu().numpy()
    np.savez(a.out, x=x, z=d[["z_" + k for k in DIMS]].to_numpy("f4"), **{k: d[k].to_numpy() for k in ("tone", "words", "share")})
    print(len(d), "clips ->", a.out)


def balance(*labels):
    """Weights that give every combination of the labels the same total."""
    k = pd.Series(list(zip(*labels)))
    return (1 / k.map(k.value_counts())).to_numpy(float)


def fit_voice(x, y, w, seed, steps=1200, batch=512):
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    x = (x - mu) / sd
    body = nn.Sequential(nn.Dropout(0.3), nn.Linear(x.shape[1], 256), nn.GELU(), nn.Dropout(0.5)).to(x.device)
    out = nn.Linear(256, 3).to(x.device)
    opt = torch.optim.AdamW([*body.parameters(), *out.parameters()], 3e-4, weight_decay=0.1)
    p = w / w.sum()
    for _ in range(steps):
        i = torch.multinomial(p, batch, replacement=True)
        loss = F.cross_entropy(out(body(x[i])), y[i], label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(mu=mu, sd=sd, W1=body[1].weight, b1=body[1].bias, W2=out.weight, b2=out.bias)


def fit_words(z, y, w):
    mu, sd = z.mean(0), z.std(0) + 1e-6
    z = (z - mu) / sd
    W = torch.zeros(3, 3, requires_grad=True)
    b = torch.zeros(3, requires_grad=True)
    w = w * 16000 / w.sum()
    opt = torch.optim.LBFGS([W, b], max_iter=150, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-3, tolerance_change=1e-7)

    def loss():
        opt.zero_grad()
        v = (w * F.cross_entropy(z @ W + b, y, reduction="none")).sum() + (W ** 2).sum() / 2
        v.backward()
        return v
    opt.step(loss)
    return dict(mean=mu, sd=sd, coef=W, intercept=b)


def fit(a):
    d = np.load(a.features)
    w = np.zeros(len(d["x"]))
    for s in np.unique(d["share"]):
        i = d["share"] == s
        g = balance(d["tone"][i], d["words"][i])
        w[i] = g / g.sum() * s
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, w = torch.tensor(d["x"], device=dev), torch.tensor(d["tone"] + 1, device=dev).long(), torch.tensor(w, dtype=torch.float32, device=dev)
    heads = [fit_voice(x, y, w, s) for s in range(a.seeds)]
    np.savez(a.out, **{k: np.stack([h[k].detach().cpu().numpy() for h in heads]) for k in heads[0]})
    i = d["share"] == 1
    t = fit_words(torch.tensor(d["z"][i]), torch.tensor(d["words"][i] + 1).long(), torch.tensor(balance(d["words"][i]), dtype=torch.float32))
    json.dump({"dims": DIMS, **{k: np.round(v.detach().numpy(), 6).tolist() for k, v in t.items()}}, open(a.words_json, "w"), indent=1)
    print("wrote", a.out, "and", a.words_json)


if __name__ == "__main__":
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.join(here, "..", "..", "browser_export")]
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["features", "fit"])
    for k in ("table", "ckpt", "base", "features", "out", "words-json"):
        ap.add_argument("--" + k)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    {"features": features, "fit": fit}[a.step](a)
