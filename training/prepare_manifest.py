"""
Build one training manifest CSV from any mix of corpora.

Output columns:
  path, speaker, split, arousal, valence, dominance, label, source
VAD values are on 0-1 (blank if the corpus has none). label is blank if none.
split is train / dev / test. Corpora with no official split get a
speaker-independent split, so no speaker appears in two splits.

Examples
  # MSP-Podcast (academic licence from UT Dallas, free with an institution-signed agreement)
  python prepare_manifest.py --msp_labels MSP/Labels/labels_consensus.csv --msp_audio MSP/Audios \
      --out data/manifest.csv

  # add CREMA-D (categorical only, 91 actors) and your own labelled recordings
  python prepare_manifest.py --msp_labels ... --msp_audio ... \
      --crema_dir CREMA-D/AudioWAV --own_csv data/my_recordings.csv --out data/manifest.csv

Your own CSV needs at least: path, speaker. Optional: arousal, valence, dominance
(on 1-7, 1-5 or 0-1; set --own_scale), label, split.
"""
import argparse
import hashlib
import os

import pandas as pd

MSP_CLASS = {"A": "angry", "S": "sad", "H": "happy", "U": "surprise", "F": "fear",
             "D": "disgust", "C": "contempt", "N": "neutral"}   # O (other) / X (no agreement) dropped
CREMA_CLASS = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


def scale01(x, lo, hi):
    return (x - lo) / (hi - lo)


def speaker_split(speaker: str, dev=0.1, test=0.1) -> str:
    h = int(hashlib.md5(str(speaker).encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "dev" if h < test + dev else "train"


def load_msp(labels_csv, audio_dir, keep_test3=False):
    df = pd.read_csv(labels_csv)
    split_map = {"Train": "train", "Development": "dev", "Test1": "test", "Test2": "test2"}
    if keep_test3:
        split_map["Test3"] = "test3"   # labels are hidden for Test3
    df = df[df["Split_Set"].isin(split_map)]
    out = pd.DataFrame({
        "path": df["FileName"].map(lambda f: os.path.join(audio_dir, f)),
        "speaker": "msp_" + df["SpkrID"].astype(str),
        "split": df["Split_Set"].map(split_map),
        "arousal": scale01(df["EmoAct"], 1, 7),
        "valence": scale01(df["EmoVal"], 1, 7),
        "dominance": scale01(df["EmoDom"], 1, 7),
        "label": df["EmoClass"].map(MSP_CLASS),
        "source": "msp-podcast",
    })
    # Unknown speakers ("Unknown") must not leak across splits: keep the official split.
    return out


def load_crema(crema_dir):
    rows = []
    for f in sorted(os.listdir(crema_dir)):
        if not f.lower().endswith(".wav"):
            continue
        parts = f[:-4].split("_")          # 1001_DFA_ANG_XX.wav
        if len(parts) < 3 or parts[2] not in CREMA_CLASS:
            continue
        spk = "crema_" + parts[0]
        rows.append({"path": os.path.join(crema_dir, f), "speaker": spk, "split": speaker_split(spk),
                     "arousal": None, "valence": None, "dominance": None,
                     "label": CREMA_CLASS[parts[2]], "source": "crema-d"})
    return pd.DataFrame(rows)


def load_own(csv, scale):
    df = pd.read_csv(csv)
    lo, hi = {"1-7": (1, 7), "1-5": (1, 5), "0-1": (0, 1)}[scale]
    out = pd.DataFrame({"path": df["path"], "speaker": "own_" + df["speaker"].astype(str)})
    for d in ("arousal", "valence", "dominance"):
        out[d] = scale01(df[d], lo, hi) if d in df else None
    out["label"] = df["label"] if "label" in df else None
    out["split"] = df["split"] if "split" in df else out["speaker"].map(speaker_split)
    out["source"] = "own"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msp_labels")
    ap.add_argument("--msp_audio")
    ap.add_argument("--crema_dir")
    ap.add_argument("--own_csv")
    ap.add_argument("--own_scale", default="1-7", choices=["1-7", "1-5", "0-1"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parts = []
    if a.msp_labels:
        parts.append(load_msp(a.msp_labels, a.msp_audio))
    if a.crema_dir:
        parts.append(load_crema(a.crema_dir))
    if a.own_csv:
        parts.append(load_own(a.own_csv, a.own_scale))
    if not parts:
        ap.error("give at least one corpus")
    df = pd.concat(parts, ignore_index=True)
    missing = ~df["path"].map(os.path.exists)
    if missing.any():
        print(f"warning: {missing.sum()} files not found, dropping them")
        df = df[~missing]

    # sanity: no speaker in more than one split
    leak = df.groupby("speaker")["split"].nunique()
    leak = leak[leak > 1]
    if len(leak):
        print(f"warning: {len(leak)} speakers appear in several splits (e.g. {list(leak.index[:3])})")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["source", "split"]).size().to_string())
    print(f"wrote {len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
