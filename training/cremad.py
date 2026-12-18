"""
CREMA-D: download, manifest, and voice-model predictions.

CREMA-D (Cao et al. 2014; ODbL/DbCL) has 7,442 clips from 91 actors saying 12
lexically neutral sentences in six emotions. Crucially for this project, each
clip was also rated by crowd listeners from the *audio alone* (VoiceVote and
VoiceLevel in processedResults/summaryTable.csv). That is exactly the
construct the voice channel claims to measure: what a listener hears in the
voice, independent of the words.

  # login node (needs internet): audio + rating tables
  python cremad.py download --root data/cremad
  python cremad.py manifest --root data/cremad --out data/cremad/manifest.csv
  # GPU or CPU node: run the app's own inference code on every clip
  ACOUSTIC_DEVICE=cuda python cremad.py predict --manifest data/cremad/manifest.csv --out eval/cremad_voice_preds.csv

Speaker split (fixed, seed 7): 30% of actors -> "calib" (fit calibration and
fusion parameters), 70% -> "test" (report only). No actor is in both.
"""
import argparse
import glob
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

GH = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
EMO = {"ANG": "A", "DIS": "D", "FEA": "F", "HAP": "H", "NEU": "N", "SAD": "S"}
LEVEL = {"LO": 1, "MD": 2, "HI": 3, "XX": 0, "X": 0}


def download(a):
    """Rating tables from the repo, WAVs through GitHub's LFS media endpoint (no git-lfs needed)."""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(a.root, "AudioWAV"), exist_ok=True)
    for rel in ("processedResults/summaryTable.csv", "VideoDemographics.csv", "SentenceFilenames.csv"):
        dst = os.path.join(a.root, os.path.basename(rel))
        if not os.path.exists(dst):
            urllib.request.urlretrieve(GH + rel, dst)
    names = pd.read_csv(os.path.join(a.root, "SentenceFilenames.csv")).Filename.tolist()
    media = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/"

    def get(n):
        dst = os.path.join(a.root, "AudioWAV", n + ".wav")
        if not os.path.exists(dst):
            urllib.request.urlretrieve(media + n + ".wav", dst)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, names))
    print("wav files:", len(glob.glob(os.path.join(a.root, "AudioWAV", "*.wav"))))


def manifest(a):
    wavs = sorted(glob.glob(os.path.join(a.root, "AudioWAV", "*.wav")))
    rows = []
    for w in wavs:
        stem = os.path.splitext(os.path.basename(w))[0]
        parts = stem.split("_")
        if len(parts) != 4 or parts[2] not in EMO:
            continue
        rows.append({"path": os.path.abspath(w), "file": stem, "speaker": int(parts[0]), "sentence": parts[1],
                     "intended": EMO[parts[2]], "intended_level": LEVEL.get(parts[3], 0)})
    df = pd.DataFrame(rows).drop_duplicates("file")
    st = pd.read_csv(os.path.join(a.root, "summaryTable.csv"))
    st = st.rename(columns={"FileName": "file"})[["file", "VoiceVote", "VoiceLevel"]]
    df = df.merge(st, on="file", how="left")
    df["voice_vote"] = df.VoiceVote.astype(str)
    df["voice_vote_unique"] = ~df.voice_vote.str.contains(":") & df.voice_vote.isin(list(EMO.values()))
    df["voice_level"] = pd.to_numeric(df.VoiceLevel.astype(str).str.split(":").str[0], errors="coerce")
    demo = pd.read_csv(os.path.join(a.root, "VideoDemographics.csv")).rename(columns={"ActorID": "speaker"})
    df = df.merge(demo[["speaker", "Sex", "Age"]], on="speaker", how="left")
    spk = np.array(sorted(df.speaker.unique()))
    rng = np.random.default_rng(7)
    calib = set(rng.choice(spk, size=int(round(0.3 * len(spk))), replace=False).tolist())
    df["split"] = np.where(df.speaker.isin(calib), "calib", "test")
    df.drop(columns=["VoiceVote", "VoiceLevel"]).to_csv(a.out, index=False)
    print(f"{len(df)} clips, {len(spk)} speakers, calib speakers={len(calib)}; "
          f"unique voice votes={int(df.voice_vote_unique.sum())}")


def predict(a):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
    from services.acoustic_model import AcousticModel
    import soundfile as sf
    df = pd.read_csv(a.manifest)
    if a.limit:
        df = df.groupby("intended").head(a.limit)
    m = AcousticModel(a.model or None, categorical_id="")
    out = []
    for i, r in enumerate(df.itertuples()):
        x, sr = sf.read(r.path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        if sr != 16000:
            n = int(round(len(x) * 16000 / sr))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        p = m.predict(x)
        out.append({"file": r.file, **{f"raw_{d}": p[d] for d in ("valence", "arousal", "dominance")},
                    "dur": len(x) / 16000})
        if i % 500 == 0:
            print(i, len(df), flush=True)
    res = df.merge(pd.DataFrame(out), on="file")
    res["model"] = m.model_id
    res["model_revision"] = m.revision or ""
    res.to_csv(a.out, index=False)
    print("wrote", a.out, len(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--root", required=True)
    m = sub.add_parser("manifest"); m.add_argument("--root", required=True); m.add_argument("--out", required=True)
    p = sub.add_parser("predict"); p.add_argument("--manifest", required=True); p.add_argument("--out", required=True)
    p.add_argument("--model", default=""); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"download": download, "manifest": manifest, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()
