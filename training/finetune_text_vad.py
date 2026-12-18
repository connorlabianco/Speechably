"""
Fine-tune a text-only valence/arousal/dominance rater on EmoBank.

Why: the words channel needs a rater that never hears the audio. Gemini does
this in the app, but a local model makes the benchmark reproducible (no API
key, no model drift) and lets the app score the words when no key is given.

Data: EmoBank (Buechel & Hahn 2017, CC BY-SA 4.0), ~10k English sentences with
reader+writer VAD ratings on 1-5 and an official train/dev/test split.
  https://github.com/JULIELab/EmoBank  (corpus/emobank.csv)

Training: RoBERTa-base + linear head, loss = MSE + (1 - CCC) per dimension,
model selection on dev mean CCC only. The test split is scored once at the end.

  python finetune_text_vad.py --emobank data/emobank.csv --out runs/text-vad
Output dir: HF model + tokenizer + speechably_text_vad.json (scale info, metrics).
"""
import argparse
import json
import math
import os
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DIMS = ["valence", "arousal", "dominance"]
COLS = {"valence": "V", "arousal": "A", "dominance": "D"}


def ccc_np(p, g):
    pm, gm = p.mean(), g.mean()
    return float(2 * ((p - pm) * (g - gm)).mean() / (p.var() + g.var() + (pm - gm) ** 2 + 1e-8))


class VADRegressor(nn.Module):
    def __init__(self, base: str):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 3))

    def forward(self, input_ids, attention_mask):
        x = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)          # mean pooling
        return self.head(pooled)


def ccc_loss(p, g):
    pm, gm = p.mean(0), g.mean(0)
    pv, gv = p.var(0, unbiased=False), g.var(0, unbiased=False)
    cov = ((p - pm) * (g - gm)).mean(0)
    return (1 - 2 * cov / (pv + gv + (pm - gm) ** 2 + 1e-8)).mean()


def batches(df, tok, bs, shuffle, max_len):
    idx = list(range(len(df)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        rows = df.iloc[idx[i:i + bs]]
        enc = tok(list(rows.text), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        y = torch.tensor(rows[[f"y_{d}" for d in DIMS]].values, dtype=torch.float32)
        yield enc, y


@torch.no_grad()
def predict(model, df, tok, dev, bs=128, max_len=128):
    model.eval()
    out = []
    for enc, _ in batches(df, tok, bs, False, max_len):
        out.append(model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--base", default="roberta-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(a.emobank).dropna(subset=["text"])
    df["text"] = df.text.astype(str)
    # 1-5 -> 0-1. Then standardise with TRAIN statistics so the head regresses z-scores.
    tr = df[df.split == "train"]
    scale = {}
    for d in DIMS:
        x01 = (df[COLS[d]] - 1) / 4
        mu, sd = float(((tr[COLS[d]] - 1) / 4).mean()), float(((tr[COLS[d]] - 1) / 4).std())
        df[f"y_{d}"] = (x01 - mu) / sd
        scale[d] = {"mean01": mu, "std01": sd}
    splits = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test")}
    print({k: len(v) for k, v in splits.items()}, flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    model = VADRegressor(a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(splits["train"]) / a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    best, best_state, history = -1e9, None, []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for enc, y in batches(splits["train"], tok, a.bs, True, a.max_len):
            y = y.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                p = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
            p = p.float()
            loss = nn.functional.mse_loss(p, y) + ccc_loss(p, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        pd_dev = predict(model, splits["dev"], tok, dev)
        ccc_dev = {d: ccc_np(pd_dev[:, k], splits["dev"][f"y_{d}"].values) for k, d in enumerate(DIMS)}
        mean_dev = float(np.mean(list(ccc_dev.values())))
        history.append({"epoch": ep + 1, "train_loss": tot, "dev_ccc": ccc_dev, "dev_mean": mean_dev})
        print(json.dumps(history[-1]), flush=True)
        if mean_dev > best:
            best = mean_dev
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pt = predict(model, splits["test"], tok, dev)
    test = {}
    for k, d in enumerate(DIMS):
        g = splits["test"][f"y_{d}"].values
        test[d] = {"ccc": ccc_np(pt[:, k], g), "pearson": float(np.corrcoef(pt[:, k], g)[0, 1])}
    print("TEST", json.dumps(test), flush=True)

    os.makedirs(a.out, exist_ok=True)
    model.enc.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    torch.save(model.head.state_dict(), os.path.join(a.out, "vad_head.pt"))
    meta = {"format": "speechably-text-vad/1", "base": a.base, "dims": DIMS, "pooling": "mean",
            "target": "z-score of EmoBank (x-1)/4 using train mean/std", "scale": scale,
            "max_len": a.max_len, "history": history, "best_dev_mean_ccc": best, "test": test,
            "n": {k: len(v) for k, v in splits.items()}, "seed": a.seed}
    with open(os.path.join(a.out, "speechably_text_vad.json"), "w") as f:
        json.dump(meta, f, indent=2)
    pdv = predict(model, splits["dev"], tok, dev)
    for name, arr in (("test", pt), ("dev", pdv)):
        preds = splits[name][["id", "text", "V", "A", "D"]].copy()
        for k, d in enumerate(DIMS):
            preds[f"pred_z_{d}"] = arr[:, k]
        preds.to_csv(os.path.join(a.out, f"{name}_predictions.csv"), index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
