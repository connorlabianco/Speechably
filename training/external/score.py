"""
Scores recordings with the voice models. Nothing is trained or tuned here.

  python score.py audio   --videos <folder of clips> --wav <folder>              any video or audio file to 16 kHz mono WAV
  python score.py voice   --wav <folder> --windows w.json --onnx voice.onnx --out voice.csv
  python score.py server  --wav <folder> --windows w.json --out server.csv       the larger model behind the Python server
  python score.py words   --wav <folder> --onnx text.onnx --tokenizer <folder> --tone tone.json --out words.csv
"""
import argparse
import csv
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SR = 16000
CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def wav(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR and x.ndim == 1, path
    return x


def to_wav(job):
    import av
    import soundfile as sf
    src, dst = job
    try:
        with av.open(src) as f:
            r = av.AudioResampler(format="s16", layout="mono", rate=SR)
            y = [g.to_ndarray()[0] for fr in f.decode(audio=0) for g in r.resample(fr)] + [g.to_ndarray()[0] for g in r.resample(None)]
        sf.write(dst, np.concatenate(y), SR, subtype="PCM_16")
        return None
    except Exception as e:  # noqa: BLE001 - reported with the file name
        return f"{src}: {type(e).__name__}: {e}"


def average(x, windows, run):
    """Same rule as scoreWindows in frontend/public/scoring.mjs."""
    y, w = [], []
    for s, e in windows:
        c = x[int(s * SR):int(e * SR)]
        if len(c) < int(0.3 * SR):
            continue
        y.append(run(np.pad(c, (0, max(0, SR // 2 - len(c))))))
        w.append(e - s)
    return np.average(y, axis=0, weights=w) if y else None


def start(onnx):
    global NET
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    NET = ort.InferenceSession(onnx, o, providers=["CPUExecutionProvider"])


def one(job):
    name, path, windows = job

    def run(c):
        vad, tone = NET.run(["vad", "tone"], {"audio": c[None]})
        return np.r_[tone[0], np.clip(vad[0], 0, 1)]
    return name, average(wav(path), windows, run)


def save(out, header, rows):
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([n, *([""] * (len(header) - 1) if v is None else [f"{q:.6f}" for q in v])] for n, v in rows)
    print(len(rows), "rows,", sum(v is None for _, v in rows), "without a reading ->", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["audio", "voice", "server", "words"])
    for k in ("videos", "wav", "windows", "onnx", "out", "tokenizer", "tone"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    if a.step == "audio":
        src = sorted(p for p in glob.glob(a.videos + "/**/*.*", recursive=True) if p.lower().endswith((".mp4", ".wav", ".mkv")))
        os.makedirs(a.wav, exist_ok=True)
        jobs = [(p, os.path.join(a.wav, "__".join(os.path.relpath(p, a.videos).split(os.sep)).rsplit(".", 1)[0] + ".wav")) for p in src]
        with ProcessPoolExecutor(CPUS) as ex:
            bad = [e for e in ex.map(to_wav, jobs, chunksize=8) if e]
        print(len(jobs), "files,", len(bad), "failed", *bad[:20], sep="\n")
        return
    files = {os.path.basename(p)[:-4]: p for p in sorted(glob.glob(a.wav + "/*.wav"))}
    if a.step == "words":
        import onnxruntime as ort
        from faster_whisper import WhisperModel
        from transformers import AutoTokenizer
        asr = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=CPUS)
        tok, net = AutoTokenizer.from_pretrained(a.tokenizer), ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        c = json.load(open(a.tone))["words"]
        rows, texts = [], {}
        for n, p in files.items():
            texts[n] = t = " ".join(s.text.strip() for s in asr.transcribe(p, language="en")[0])
            e = tok(t or ".", truncation=True, max_length=128, return_tensors="np")
            z = net.run(None, {k: e[k].astype("i8") for k in ("input_ids", "attention_mask")})[0][0]
            q = (z - np.array(c["mean"])) / np.array(c["sd"]) @ np.array(c["coef"]) + np.array(c["intercept"])
            q = np.exp(q - q.max())
            rows.append((n, q / q.sum()))
        json.dump(texts, open(a.out + ".texts.json", "w"))
        return save(a.out, ["clip", "words_unhappy", "words_neutral", "words_happy"], rows)
    win = json.load(open(a.windows))
    if a.step == "voice":
        with ProcessPoolExecutor(CPUS, initializer=start, initargs=(a.onnx,)) as ex:
            rows = list(ex.map(one, [(n, p, win[n]["windows"]) for n, p in files.items()], chunksize=4))
        return save(a.out, ["clip", "unhappy", "neutral", "happy", "vad0", "vad1", "vad2"], rows)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))
    from services.acoustic_model import AcousticModel
    m = AcousticModel()
    m.load()
    keys = ["arousal", "dominance", "valence"]
    save(a.out, ["clip", *keys], [(n, average(wav(p), win[n]["windows"], lambda c: np.array([m.predict(c)[k] for k in keys]))) for n, p in files.items()])


if __name__ == "__main__":
    main()
