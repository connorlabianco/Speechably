"""
MUStARD (Castro et al. 2019, MIT): 690 TV-show utterances, half sarcastic.
An out-of-domain, real-speech check for the disagreement score: sarcasm is the
textbook case of tone contradicting words, but in TV dialogue it often lives in
context and timing rather than tone, so expect a modest number. The fitted
fusion config is applied zero-shot; nothing is tuned on MUStARD.

  python mustard.py prepare --root data/mustard          # unzip utterance clips, 16 kHz mono WAV
  ACOUSTIC_DEVICE=cuda TEXT_AFFECT_MODEL=runs/text-vad-roberta \
      python mustard.py predict --root data/mustard --out eval/mustard_preds.csv
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))


def prepare(a):
    z = zipfile.ZipFile(os.path.join(a.root, "mmsd_raw_data.zip"))
    names = [n for n in z.namelist() if n.startswith("utterances_final/") and n.endswith(".mp4")]
    vid = os.path.join(a.root, "video"); wav = os.path.join(a.root, "wav")
    os.makedirs(vid, exist_ok=True); os.makedirs(wav, exist_ok=True)
    ff = os.environ.get("FFMPEG_PATH", "ffmpeg")
    for n in names:
        mp4 = os.path.join(vid, os.path.basename(n))
        out = os.path.join(wav, os.path.basename(n)[:-4] + ".wav")
        if os.path.exists(out):
            continue
        with z.open(n) as src, open(mp4, "wb") as dst:
            dst.write(src.read())
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", mp4, "-ac", "1", "-ar", "16000", out],
                       check=True)
        os.remove(mp4)
    print("wav clips:", len(os.listdir(wav)))


def predict(a):
    import soundfile as sf
    from services.acoustic_model import AcousticModel
    from services.text_affect import TextAffectModel
    meta = json.load(open(os.path.join(a.root, "sarcasm_data.json")))
    am = AcousticModel(categorical_id="")
    tm = TextAffectModel(os.environ["TEXT_AFFECT_MODEL"])
    ids = [k for k in meta if os.path.exists(os.path.join(a.root, "wav", k + ".wav"))]
    words = tm.rate([meta[k]["utterance"] for k in ids])
    rows = []
    for k, w in zip(ids, words):
        x, sr = sf.read(os.path.join(a.root, "wav", k + ".wav"), dtype="float32")
        v = am.predict(x)
        rows.append({"id": k, "show": meta[k]["show"], "speaker": meta[k]["speaker"],
                     "utterance": meta[k]["utterance"], "sarcasm": int(meta[k]["sarcasm"]),
                     "n_words": len(meta[k]["utterance"].split()), "dur": len(x) / 16000,
                     **{f"raw_{d}": v[d] for d in ("valence", "arousal", "dominance")},
                     **{f"w_{d}": w[d] for d in ("valence", "arousal", "dominance")},
                     "lex": w["lexical_intensity"]})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--root", required=True)
    q = sub.add_parser("predict"); q.add_argument("--root", required=True); q.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else predict(a)
