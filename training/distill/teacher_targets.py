"""
Teacher targets for distilling the voice model (GPU).

The teacher is the shipped voice model (3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes @00d0e12,
WavLM-large). It labels audio it was never evaluated on:
  - CREMA-D calibration speakers (never the test speakers), each clip plus 4 perturbed copies
    (speed 0.9 / 1.1, gain, added noise) so the student sees the teacher's emotional range;
    20% of the calibration speakers are kept apart, unperturbed, for validation;
  - LibriSpeech train-clean-100 (CC BY 4.0), one random crop per utterance.
Every clip is cropped to one of a few fixed lengths, so batches need no padding and the teacher runs
exactly as it does in the app: one unpadded utterance, normalisation inside, full-frame pooling.
Saved per length: int16 audio, the teacher's raw scores [arousal, dominance, valence] and its pooled
2048-d utterance embedding (the student matches both).

  python teacher_targets.py --cremad data/cremad/manifest.csv --librispeech data/librispeech/LibriSpeech/train-clean-100 \
      --out data/distill --batch-seconds 320
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "browser_export"))
from export_voice import VoiceVAD, load_original  # noqa: E402

SR = 16000
CREMA_LENGTHS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
LIBRI_LENGTHS = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0]


class Teacher(VoiceVAD):
    def forward(self, audio):
        x = (audio - self.mean) / (self.std + 1e-6)
        h = self.ssl(x).last_hidden_state
        a = torch.tanh(self.sap_linear(h))
        w = F.softmax(torch.matmul(a, self.attention).squeeze(-1), dim=1).unsqueeze(-1)
        mu = torch.sum(h * w, dim=1)
        rh = torch.sqrt((torch.sum((h ** 2) * w, dim=1) - mu ** 2).clamp(min=1e-5))
        pooled = torch.cat((mu, rh), 1)
        return self.reg(pooled), pooled


def crop(x, lengths, rng):
    fit = [s for s in lengths if int(s * SR) <= len(x)]
    if not fit:
        return None, None
    n = int(max(fit) * SR)
    o = rng.integers(0, len(x) - n + 1)
    return x[o:o + n], max(fit)


def perturb(x, kind, rng):
    if kind == "speed0.9":
        return torchaudio.functional.resample(torch.from_numpy(x), int(SR * 0.9), SR).numpy()
    if kind == "speed1.1":
        return torchaudio.functional.resample(torch.from_numpy(x), int(SR * 1.1), SR).numpy()
    if kind == "gain":
        return np.clip(x * 10 ** (rng.uniform(-8, 6) / 20), -1, 1)
    if kind == "noise":
        snr = rng.uniform(10, 30)
        n = rng.standard_normal(len(x)).astype(np.float32)
        return np.clip(x + n * np.sqrt(np.mean(x ** 2) / 10 ** (snr / 10)), -1, 1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad", required=True)
    ap.add_argument("--librispeech", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-seconds", type=float, default=320)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: items per source")
    ap.add_argument("--workers", type=int, default=8, help="threads decoding LibriSpeech")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    m = pd.read_csv(a.cremad)
    calib = m[m.split == "calib"]
    spk = np.array(sorted(calib.speaker.unique()))
    val_spk = set(rng.choice(spk, size=int(round(0.2 * len(spk))), replace=False).tolist())
    items = []   # (audio float32, length, source, name, split)
    for r in calib.itertuples():
        if a.limit and len(items) >= a.limit:
            break
        x, sr = sf.read(r.path, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); assert sr == SR
        val = r.speaker in val_spk
        for kind in (["orig"] if val else ["orig", "speed0.9", "speed1.1", "gain", "noise"]):
            y, L = crop(perturb(x, kind, rng).astype(np.float32), CREMA_LENGTHS, rng)
            if y is not None:
                items.append((y, L, "cremad", f"{os.path.basename(r.path)}:{kind}", "val" if val else "train"))
    n_crema = len(items)
    flacs = sorted(glob.glob(os.path.join(a.librispeech, "*", "*", "*.flac")))
    if a.limit:
        flacs = flacs[:a.limit]
    # Decode in parallel threads (libsndfile releases the GIL); crop in order so the result is seeded.
    with ThreadPoolExecutor(a.workers) as pool:
        decoded = pool.map(lambda p: sf.read(p, dtype="float32"), flacs)
        for p, (x, sr) in zip(flacs, decoded):
            assert sr == SR
            y, L = crop(x, LIBRI_LENGTHS, rng)
            if y is not None:
                items.append((y, L, "librispeech", os.path.basename(p), "train"))
    print(f"{n_crema} CREMA-D items ({len(val_spk)} validation speakers), {len(items) - n_crema} LibriSpeech items", flush=True)

    dev = torch.device("cuda")
    teacher = Teacher(load_original()).eval().to(dev)
    torch.backends.cuda.matmul.allow_tf32 = False   # V100 has no TF32; keep fp32 targets exact anyway
    meta = {"val_speakers": sorted(map(int, val_spk)), "lengths": {}, "teacher": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes@00d0e12"}
    t0, done = time.time(), 0
    for L in sorted({it[1] for it in items}):
        group = [it for it in items if it[1] == L]
        bs = max(1, int(a.batch_seconds // L))
        audio = np.stack([it[0] for it in group])
        outs, pooled = [], []
        with torch.no_grad():
            for i in range(0, len(group), bs):
                y, p = teacher(torch.from_numpy(audio[i:i + bs]).to(dev))
                outs.append(y.float().cpu().numpy()); pooled.append(p.half().cpu().numpy())
        done += len(group)
        tag = f"len{int(L * 1000):05d}"
        np.save(os.path.join(a.out, tag + "_audio.npy"), np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16))
        np.save(os.path.join(a.out, tag + "_vad.npy"), np.concatenate(outs))
        np.save(os.path.join(a.out, tag + "_pooled.npy"), np.concatenate(pooled))
        pd.DataFrame([{"source": it[2], "name": it[3], "split": it[4]} for it in group]).to_csv(os.path.join(a.out, tag + "_meta.csv"), index=False)
        meta["lengths"][tag] = {"seconds": L, "n": len(group)}
        print(f"{tag}: {len(group)} clips, {done}/{len(items)} done, {time.time() - t0:.0f} s, "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak", flush=True)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
