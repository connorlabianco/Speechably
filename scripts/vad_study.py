"""
Where speech detection should give up: level contrast (95th minus 3rd percentile frame energy) and loud
level for real speech recordings vs silence and synthetic noise. Backs MIN_CONTRAST_DB and
MIN_SPEECH_DBFS in backend/services/segmentation.py.
  python scripts/vad_study.py --cremad data/cremad/manifest.csv --librispeech data/librispeech_dummy/manifest.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services.segmentation import frame_rms_db  # noqa: E402


def stats(x):
    db, _ = frame_rms_db(x.astype(np.float32))
    return float(np.percentile(db, 3)), float(np.percentile(db, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad", required=True)
    ap.add_argument("--librispeech", required=True)
    a = ap.parse_args()
    rows = []
    for kind, man in (("cremad", a.cremad), ("librispeech", a.librispeech)):
        for p in pd.read_csv(man).path:
            x, _ = sf.read(p, dtype="float32")
            rows.append((kind, os.path.basename(p), *stats(x if x.ndim == 1 else x.mean(1))))
    rng, sr = np.random.default_rng(0), 16000
    t = np.arange(4 * sr) / sr

    def pink(n):
        f = np.fft.rfft(rng.standard_normal(n))
        return np.fft.irfft(f / np.maximum(1, np.sqrt(np.arange(len(f)))), n)
    noise = {"silence": np.zeros(4 * sr), "dither_1lsb": rng.integers(-1, 2, 4 * sr) / 32768,
             "hum_60hz": 0.05 * np.sin(2 * np.pi * 60 * t), "tone_220_clipped": np.clip(1.5 * np.sin(2 * np.pi * 220 * t), -1, 1)}
    for lvl in (0.001, 0.01, 0.03, 0.1, 0.3):
        noise[f"white_{lvl}"] = lvl * rng.standard_normal(4 * sr)
        p = pink(4 * sr); noise[f"pink_{lvl}"] = lvl * p / p.std()
        b = np.cumsum(rng.standard_normal(4 * sr)); b -= np.convolve(b, np.ones(400) / 400, "same")
        noise[f"brown_{lvl}"] = lvl * b / b.std()
    for k, x in noise.items():
        rows.append(("nonspeech", k, *stats(x)))
    d = pd.DataFrame(rows, columns=["kind", "name", "floor", "loud"])
    d["contrast"] = d.loud - d.floor
    print(d.groupby("kind")["contrast"].describe(percentiles=[0.01, 0.05, 0.5]).round(2).to_string())
    speech = d[(d.kind != "nonspeech") & (d.loud > -119)]   # one CREMA-D file (1076_MTI_SAD_XX) is all zeros
    print("speech: min contrast %.1f dB, min loud %.1f dBFS" % (speech.contrast.min(), speech.loud.min()))
    gate = (d.contrast < 3) | (d.loud < -60)
    print("speech clips rejected:", int(gate[speech.index].sum()), "of", len(speech))
    print("non-speech rejected:", d[(d.kind == "nonspeech") & gate].name.tolist())
    print("non-speech still passing:", d[(d.kind == "nonspeech") & ~gate].name.tolist())


if __name__ == "__main__":
    main()
