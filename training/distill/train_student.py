"""
Distil the voice model into WavLM-base-plus (GPU, mixed precision).

Student: WavLM-base-plus (95M) + attentive statistics pooling + a projection to the teacher's 2048-d
pooled embedding + the teacher's own regression head (initialised from the teacher, fine-tuned slowly).
Loss: standardised MSE on the teacher's three raw scores + standardised MSE on its pooled embedding.
Same input contract as the teacher: raw 16 kHz audio, the teacher's normalisation inside the model.
Batches hold clips of one fixed length (no padding), drawn from teacher_targets.py output held in RAM.
Model selection uses the validation speakers only; CREMA-D test speakers are never seen here.

  python train_student.py --data data/distill --base hf_cache/.../wavlm-base-plus --out runs/voice-student
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from transformers import WavLMModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "browser_export"))
from export_voice import load_original  # noqa: E402


class Student(nn.Module):
    def __init__(self, base, teacher):
        super().__init__()
        cfg = teacher.config
        self.register_buffer("mean", torch.tensor(float(cfg.mean)))
        self.register_buffer("std", torch.tensor(float(cfg.std)))
        self.ssl = WavLMModel.from_pretrained(base)
        self.ssl.feature_extractor._freeze_parameters()
        d = self.ssl.config.hidden_size
        self.sap_linear = nn.Linear(d, d)
        self.attention = nn.Parameter(torch.randn(d, 1) * 0.02)
        self.proj = nn.Linear(2 * d, 2048)
        self.reg = teacher.ser_model          # teacher's head: 2048 -> 1024 -> 3

    def pooled(self, audio):
        x = (audio - self.mean) / (self.std + 1e-6)
        h = self.ssl(x).last_hidden_state
        a = torch.tanh(self.sap_linear(h))
        w = F.softmax(torch.matmul(a, self.attention).squeeze(-1), dim=1).unsqueeze(-1)
        mu = torch.sum(h * w, dim=1)
        rh = torch.sqrt((torch.sum((h ** 2) * w, dim=1) - mu ** 2).clamp(min=1e-5))
        return self.proj(torch.cat((mu, rh), 1))

    def forward(self, audio):
        return self.reg(self.pooled(audio))


def ccc(a, b):
    ma, mb = a.mean(0), b.mean(0)
    return 2 * ((a - ma) * (b - mb)).mean(0) / (a.var(0) + b.var(0) + (ma - mb) ** 2 + 1e-12)


def load(data):
    groups = []
    for f in sorted(glob.glob(os.path.join(data, "len*_audio.npy"))):
        tag = os.path.basename(f)[:-10]
        meta = pd.read_csv(os.path.join(data, tag + "_meta.csv"))
        groups.append({"tag": tag, "audio": np.load(f), "vad": np.load(os.path.join(data, tag + "_vad.npy")),
                       "pooled": np.load(os.path.join(data, tag + "_pooled.npy")), "meta": meta})
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-seconds", type=float, default=160)
    ap.add_argument("--crema-share", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--feat-weight", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    dev = torch.device("cuda")
    groups = load(a.data)
    # train / val index lists per group and per source
    pools = {"cremad": [], "librispeech": []}
    val = []
    for gi, g in enumerate(groups):
        for src in pools:
            idx = np.where((g["meta"].split == "train") & (g["meta"].source == src))[0]
            if len(idx):
                pools[src].append((gi, idx))
        vi = np.where(g["meta"].split == "val")[0]
        if len(vi):
            val.append((gi, vi))
    tr_vad = np.concatenate([g["vad"][i] for gi, i in pools["cremad"] + pools["librispeech"] for g in [groups[gi]]])
    tr_pool = np.concatenate([g["pooled"][i].astype(np.float32) for gi, i in pools["cremad"] + pools["librispeech"] for g in [groups[gi]]])
    vad_mu, vad_sd = [torch.tensor(v, device=dev) for v in (tr_vad.mean(0), tr_vad.std(0) + 1e-6)]
    pool_mu, pool_sd = [torch.tensor(v, device=dev) for v in (tr_pool.mean(0), tr_pool.std(0) + 1e-3)]
    n_val = sum(len(i) for _, i in val)
    print({k: sum(len(i) for _, i in v) for k, v in pools.items()}, "val", n_val, flush=True)

    teacher = load_original()
    model = Student(a.base, teacher).to(dev)
    del teacher
    head = [p for n, p in model.named_parameters() if not n.startswith("ssl.") and p.requires_grad]
    body = [p for n, p in model.named_parameters() if n.startswith("ssl.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.01)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.cuda.amp.GradScaler()
    ckpt = os.path.join(a.out, "last.pt")
    step, best, history = 0, -1.0, []
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); step, best, history = st["step"], st["best"], st["history"]
        print("resumed at step", step, flush=True)

    def batch(src):
        gi, idx = pools[src][rng.choice(len(pools[src]), p=np.array([len(i) for _, i in pools[src]]) / sum(len(i) for _, i in pools[src]))]
        g = groups[gi]
        n = max(1, int(a.batch_seconds // (g["audio"].shape[1] / 16000)))   # same seconds of audio per batch
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
        x = torch.from_numpy(g["audio"][pick].astype(np.float32) / 32767).to(dev, non_blocking=True)
        return x, torch.from_numpy(g["vad"][pick]).to(dev), torch.from_numpy(g["pooled"][pick].astype(np.float32)).to(dev)

    @torch.no_grad()
    def evaluate():
        model.eval(); P, T = [], []
        for gi, vi in val:
            g = groups[gi]
            for i in range(0, len(vi), 64):
                x = torch.from_numpy(g["audio"][vi[i:i + 64]].astype(np.float32) / 32767).to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    P.append(model(x).float().cpu())
                T.append(torch.from_numpy(g["vad"][vi[i:i + 64]]))
        model.train()
        if not P:
            return {"ccc": [], "ccc_mean": float("nan"), "mae": float("nan")}
        P, T = torch.cat(P), torch.cat(T)
        c = ccc(P, T)
        return {"ccc": c.tolist(), "ccc_mean": float(c.mean()), "mae": float((P - T).abs().mean())}

    model.train(); t0 = time.time(); run = []
    while step < a.steps:
        src = "cremad" if rng.random() < a.crema_share else "librispeech"
        if not pools[src]:
            src = "librispeech" if src == "cremad" else "cremad"
        x, tv, tp = batch(src)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model.pooled(x)
            y = model.reg(p)
        loss_out = (((y.float() - tv) / vad_sd) ** 2).mean()
        loss_feat = (((p.float() - tp) / pool_sd) ** 2).mean()
        loss = loss_out + a.feat_weight * loss_feat
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        run.append((loss_out.item(), loss_feat.item()))
        if step % 100 == 0:
            lo, lf = np.mean(run, 0); run = []
            print(f"step {step} out {lo:.4f} feat {lf:.4f} {time.time() - t0:.0f}s "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(); ev["step"] = step; history.append(ev)
            print("val", json.dumps(ev), flush=True)
            if not ev["ccc"] or ev["ccc_mean"] > best:
                best = ev["ccc_mean"]
                torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "best": best, "history": history}, ckpt)
    json.dump({"history": history, "best_val_ccc_mean": best, "args": vars(a)}, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
