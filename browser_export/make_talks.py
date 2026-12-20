"""Short multi-sentence 'talks' from held-out CREMA-D test speakers: 6 clips of one speaker with
0.6-1.0 s pauses (-65 dBFS noise, not digital silence). Used to compare the browser with the server.
  python make_talks.py data/cremad/manifest.csv agreement      (writes agreement/audio/*.wav, agreement/talks.json)"""
import json
import os
import sys

import numpy as np, pandas as pd, soundfile as sf
manifest, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, "audio"), exist_ok=True)
rng = np.random.default_rng(42)
m = pd.read_csv(manifest)
t = m[(m.split == "test") & (m.file != "1076_MTI_SAD_XX")]
meta = []
spk = sorted(t.speaker.unique())
for i in range(60):
    s = spk[i % len(spk)]
    rows = t[t.speaker == s].sample(6, random_state=int(rng.integers(1e9)))
    parts, clips, pos = [], [], 0.0
    for r in rows.itertuples():
        x, sr = sf.read(r.path, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
        gap = rng.uniform(0.6, 1.0)
        g = (rng.standard_normal(int(gap * sr)) * 10 ** (-65 / 20)).astype(np.float32)
        parts += [g, x]; clips.append({"file": r.file, "start": pos + gap, "end": pos + gap + len(x) / sr, "intended": r.intended})
        pos += gap + len(x) / sr
    parts.append((rng.standard_normal(int(0.6 * sr)) * 10 ** (-65 / 20)).astype(np.float32))
    name = f"talk_{i:02d}.wav"
    sf.write(os.path.join(out, "audio", name), np.concatenate(parts), 16000, subtype="PCM_16")
    meta.append({"talk": name, "speaker": int(s), "seconds": round(pos + 0.6, 2), "clips": clips})
json.dump(meta, open(os.path.join(out, "talks.json"), "w"), indent=1)
print(len(meta), "talks,", round(sum(x["seconds"] for x in meta) / 60, 1), "min")
