"""
Fine-tune a speech-emotion model for Speechably.

Trains a WavLM (or wav2vec2 / HuBERT) encoder with:
  - a regression head for arousal, dominance and valence, trained with a CCC
    loss, because concordance correlation is the standard metric for
    dimensional SER (Odyssey 2024, MSP-Podcast), and
  - an optional classification head (--labels), trained with cross-entropy.

Rows with no VAD or no label are masked out of that loss, so categorical-only
corpora like CREMA-D can be mixed with MSP-Podcast.

The output uses Speechably's format (backend/services/ser_model.py). Point the
app at it with ACOUSTIC_MODEL=<dir or hub repo>.

  pip install -r requirements-train.txt
  python finetune_ser.py --manifest data/manifest.csv --backbone microsoft/wavlm-base-plus \
      --labels angry,happy,neutral,sad --epochs 8 --batch 8 --grad_accum 4 --fp16 --out runs/wavlm-bp

Stage 2 (adapt to presentation speech), starting from stage 1 with a lower LR:
  python finetune_ser.py --manifest data/own_manifest.csv --init_from runs/wavlm-bp/best \
      --lr 1e-5 --head_lr 2e-4 --epochs 5 --freeze_layers 8 --out runs/wavlm-bp-own
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services.ser_model import DIMS, build_ser, load_ser, save_pretrained_ser  # noqa: E402

SR = 16000


# ------------------------------------------------------------------ data
def load_audio(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import torchaudio.functional as AF
        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


class SERDataset(Dataset):
    def __init__(self, df, labels, max_seconds, train):
        self.df = df.reset_index(drop=True)
        self.labels = labels
        self.max_len = int(max_seconds * SR)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = load_audio(r["path"])
        if len(x) > self.max_len:
            start = random.randint(0, len(x) - self.max_len) if self.train else (len(x) - self.max_len) // 2
            x = x[start:start + self.max_len]
        if len(x) < SR // 2:
            x = np.pad(x, (0, SR // 2 - len(x)))
        if self.train:   # light gain augmentation, which helps with laptop/phone mics
            x = x * (10 ** (random.uniform(-6, 6) / 20))
        x = (x - x.mean()) / (x.std() + 1e-7)
        vad = [r.get(d) for d in DIMS]
        has_vad = all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vad)
        lab = r.get("label")
        lab_idx = self.labels.index(lab) if (self.labels and isinstance(lab, str) and lab in self.labels) else -1
        return {"x": x.astype(np.float32), "vad": np.array(vad if has_vad else [0, 0, 0], dtype=np.float32),
                "has_vad": has_vad, "label": lab_idx}


def collate(batch):
    n = max(len(b["x"]) for b in batch)
    x = torch.zeros(len(batch), n)
    mask = torch.zeros(len(batch), n, dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b["x"])] = torch.from_numpy(b["x"])
        mask[i, :len(b["x"])] = 1
    return {"x": x, "mask": mask,
            "vad": torch.from_numpy(np.stack([b["vad"] for b in batch])),
            "has_vad": torch.tensor([b["has_vad"] for b in batch]),
            "label": torch.tensor([b["label"] for b in batch])}


# --------------------------------------------------------------- metrics
def ccc(pred, gold):
    pm, gm = pred.mean(0), gold.mean(0)
    pv, gv = pred.var(0, unbiased=False), gold.var(0, unbiased=False)
    cov = ((pred - pm) * (gold - gm)).mean(0)
    return 2 * cov / (pv + gv + (pm - gm) ** 2 + 1e-8)


def macro_f1(pred, gold, n):
    f1s = []
    for c in range(n):
        tp = ((pred == c) & (gold == c)).sum()
        fp = ((pred == c) & (gold != c)).sum()
        fn = ((pred != c) & (gold == c)).sum()
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, n_labels, amp):
    model.eval()
    preds, golds, cls_p, cls_g = [], [], [], []
    for b in loader:
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = model(b["x"].to(device), b["mask"].to(device))
        m = b["has_vad"]
        if m.any():
            preds.append(out["vad"][m.to(device)].float().cpu())
            golds.append(b["vad"][m])
        if n_labels and "logits" in out:
            lm = b["label"] >= 0
            if lm.any():
                cls_p.append(out["logits"][lm.to(device)].argmax(-1).cpu())
                cls_g.append(b["label"][lm])
    res = {}
    if preds:
        c = ccc(torch.cat(preds), torch.cat(golds))
        res.update({f"ccc_{d}": round(float(v), 4) for d, v in zip(DIMS, c)})
        res["ccc_mean"] = round(float(c.mean()), 4)
    if cls_p:
        p, g = torch.cat(cls_p).numpy(), torch.cat(cls_g).numpy()
        res["macro_f1"] = round(macro_f1(p, g, n_labels), 4)
        res["accuracy"] = round(float((p == g).mean()), 4)
    model.train()
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--backbone", default="microsoft/wavlm-base-plus",
                    help="wavlm-base-plus fits a 16 GB GPU; wavlm-large wants 24 GB+ (or use --grad_accum)")
    ap.add_argument("--init_from", help="continue from a Speechably-format model dir")
    ap.add_argument("--labels", default="", help="comma-separated class labels, empty = VAD only")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5, help="encoder learning rate")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--cls_weight", type=float, default=0.5)
    ap.add_argument("--max_seconds", type=float, default=8.0)
    ap.add_argument("--freeze_layers", type=int, default=0, help="freeze the lowest N transformer layers")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--push_to_hub", help="optional HF repo id, e.g. connorlabianco/speechably-ser")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = a.fp16 and device == "cuda"

    df = pd.read_csv(a.manifest)
    labels = [x.strip() for x in a.labels.split(",") if x.strip()]
    if labels:   # keep rows with VAD or with one of the labels
        df = df[df[list(DIMS)].notna().all(axis=1) | df["label"].isin(labels)]
    else:
        df = df[df[list(DIMS)].notna().all(axis=1)]
    tr, dv = df[df.split == "train"], df[df.split == "dev"]
    print(f"train {len(tr)}  dev {len(dv)}  labels {labels or '(none)'}  device {device}")

    if a.init_from:
        model = load_ser(a.init_from, device="cpu").train()
        if labels and model.labels != labels:
            raise SystemExit(f"--labels {labels} differs from init model labels {model.labels}")
        labels = model.labels
        model._backbone_name = model.ser_config.get("backbone")
    else:
        model = build_ser(a.backbone, DIMS, labels or None)
    model.freeze_feature_encoder()
    if a.freeze_layers:
        for i, layer in enumerate(model.backbone.encoder.layers):
            if i < a.freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False
    if a.grad_ckpt and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
    model.to(device)

    enc = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.01)

    # class weights against imbalance (MSP-Podcast is mostly neutral)
    class_w = None
    if labels:
        counts = tr["label"].value_counts()
        w = torch.tensor([1.0 / max(counts.get(l, 1), 1) for l in labels])
        class_w = (w / w.sum() * len(labels)).to(device)

    tl = DataLoader(SERDataset(tr, labels, a.max_seconds, True), batch_size=a.batch, shuffle=True,
                    num_workers=a.workers, collate_fn=collate, drop_last=True)
    dl = DataLoader(SERDataset(dv, labels, 15.0, False), batch_size=max(1, a.batch // 2),
                    num_workers=a.workers, collate_fn=collate)
    from transformers import get_cosine_schedule_with_warmup
    steps = a.epochs * math.ceil(len(tl) / a.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    os.makedirs(a.out, exist_ok=True)
    best, bad, log = -1e9, 0, []
    for ep in range(a.epochs):
        t0, run = time.time(), []
        for it, b in enumerate(tl):
            with torch.autocast(device_type=device.split(":")[0], enabled=amp):
                out = model(b["x"].to(device), b["mask"].to(device))
            loss = torch.zeros((), device=device)
            m = b["has_vad"].to(device)
            if m.sum() >= 2:
                loss = loss + (1 - ccc(out["vad"][m].float(), b["vad"].to(device)[m])).mean()
            if labels and "logits" in out:
                lab = b["label"].to(device)
                if (lab >= 0).any():
                    loss = loss + a.cls_weight * F.cross_entropy(out["logits"].float(), lab, weight=class_w,
                                                                 ignore_index=-1, label_smoothing=0.1)
            if not loss.requires_grad:
                continue
            scaler.scale(loss / a.grad_accum).backward()
            if (it + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            run.append(float(loss))
            if it % 50 == 0:
                print(f"ep {ep} it {it}/{len(tl)} loss {np.mean(run[-50:]):.4f}", flush=True)
        res = evaluate(model, dl, device, len(labels), amp)
        score = res.get("ccc_mean", res.get("macro_f1", 0))
        res.update(epoch=ep, train_loss=round(float(np.mean(run)) if run else float("nan"), 4),
                   minutes=round((time.time() - t0) / 60, 1))
        log.append(res)
        print(json.dumps(res), flush=True)
        if score > best:
            best, bad = score, 0
            save_pretrained_ser(model, os.path.join(a.out, "best"),
                                extra={"dev_metrics": res, "manifest": os.path.basename(a.manifest)})
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"best dev score {best:.4f} -> {os.path.join(a.out, 'best')}")

    if a.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push_to_hub, exist_ok=True, private=True)
        api.upload_folder(folder_path=os.path.join(a.out, "best"), repo_id=a.push_to_hub)
        print(f"pushed to https://huggingface.co/{a.push_to_hub}")


if __name__ == "__main__":
    main()
