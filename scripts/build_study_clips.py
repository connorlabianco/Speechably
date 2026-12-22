"""
Build the clips for the listening study (docs/STUDY.md): short MP3s plus clips.sql, which loads the
answer key into D1. The key never goes into the site's files.

  known   lines whose voice and words are known by construction, from CREMA-ASIS test speakers
  pick    everyday lines the app would flag, from AMI meetings (people talking, not acting)
  random  everyday lines the app would not flag, matched to the picks on the words' direction and length

Two steps:
  python build_study_clips.py words --ami data/ami --text-model runs/text-vad-roberta --whisper <dir> --work work/clips
  python build_study_clips.py clips --work work/clips --voice export/tone/tone_q4.onnx --text export/text/text_w8.onnx \
      --text-model runs/text-vad-roberta --known known.parquet --tone frontend/public/tone.json --out work/clips/mp3 --key clips.sql
known.parquet: columns audio (WAV or FLAC bytes), text, voice (happy, angry, sad, disgust), words (1 or -1), speaker.
"""
import argparse
import glob
import io
import json
import os
import re
import secrets
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from services.fusion import DIMS, FusionConfig, fuse_utterances, voice_reliability  # noqa: E402
from services.prosody import utterance_prosody  # noqa: E402
from services.segmentation import build_utterances, detect_speech  # noqa: E402

SR = 16000
RUDE = re.compile(r"\b(?:fuck\w*|shit\w*|bitch\w*|bastard\w*|crap|damn\w*|piss\w*|arse\w*|ass|sex\w*|dick|cock|slut|whore)\b", re.I)
HARD = re.compile(r"\b(?:kill\w*|die[ds]?|dying|dead|death\w*|suicid\w*|murder\w*|psychopath\w*|uterus|rape\w*|gun\w*)\b", re.I)


def read(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("f4")
    return x


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def start_text(path, tokenizer):
    global text, tok
    import onnxruntime as ort
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
    text = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def one_text(t):
    e = tok(t if t.strip() else ".", truncation=True, max_length=128, return_tensors="np")
    return text.run(None, {k: e[k].astype("i8") for k in ("input_ids", "attention_mask")})[0][0]


def word_z(texts, onnx_path, tokenizer, workers):
    u = sorted(set(texts))
    with ProcessPoolExecutor(workers, initializer=start_text, initargs=(onnx_path, tokenizer)) as ex:
        z = dict(zip(u, ex.map(one_text, u, chunksize=16)))
    return np.stack([z[t] for t in texts])


def word_tone(z, c):
    w = c["words"]
    return softmax((z - np.array(w["mean"])) / np.array(w["sd"]) @ np.array(w["coef"]) + np.array(w["intercept"]))


def words(a):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    keep = []
    for f in sorted(glob.glob(os.path.join(a.ami, "*.parquet"))):
        d = pd.read_parquet(f)
        d["dur"] = d.end_time - d.begin_time
        d = d[d.dur.between(3, 9) & d.text.str.split().str.len().between(7, 30) & ~d.text.str.contains(RUDE)]
        keep.append(pd.DataFrame(dict(audio=[x["bytes"] for x in d.audio], reference=d.text.values, speaker=d.speaker_id.values,
                                      meeting=d.meeting_id.values, dur=d.dur.values)))
    d = pd.concat(keep, ignore_index=True)
    print(len(d), "candidate lines", flush=True)
    pr = WhisperProcessor.from_pretrained(a.whisper)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = WhisperForConditionalGeneration.from_pretrained(a.whisper).eval().to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(d), 64):
            x = pr([read(b) for b in d.audio[i:i + 64]], sampling_rate=SR, return_tensors="pt").input_features.to(dev)
            out += pr.batch_decode(m.generate(x, max_new_tokens=100), skip_special_tokens=True)
    d["text"] = [t.strip() for t in out]

    def wer(r, h):
        r, h = [re.sub(r"[^a-z' ]", " ", s.lower()).split() for s in (r, h)]
        p = np.arange(len(h) + 1)
        for i, w in enumerate(r, 1):
            q = p.copy(); p[0] = i
            for j in range(1, len(h) + 1):
                p[j] = min(q[j] + 1, p[j - 1] + 1, q[j - 1] + (w != h[j - 1]))
        return p[-1] / max(len(r), 1)
    d["wer"] = [wer(r, h) for r, h in zip(d.reference, d.text)]
    d = d[(d.wer <= 0.35) & ~d.text.str.contains(RUDE)].reset_index(drop=True)
    os.makedirs(a.work, exist_ok=True)
    d.to_parquet(os.path.join(a.work, "ami_words.parquet"))
    print(len(d), "with a clean transcript", flush=True)


def start(path):
    global sess
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def voice(b):
    """One clip as the app hears it: trimmed to its speech, with the measurements that say if it can be judged."""
    x = read(b)
    vad = detect_speech(x)
    u = build_utterances([dict(start=0, end=len(x) / SR, text="one line")], vad, len(x) / SR)[0][0]
    p = utterance_prosody(x, vad, u.start, u.end)
    v, t = sess.run(["vad", "tone"], {"audio": x[int(u.start * SR):int(u.end * SR)][None]})
    return np.clip(v[0], 0, 1), t[0], p, u.start, u.end


def version_2(v, p, start, end, z, text, cfg):
    """Would the previous version have called this line a mismatch? Its own code decides."""
    words = dict(zip(DIMS, np.clip(0.5 + 0.18 * z, 0, 1).round(3).tolist()), confidence=0.85 if len(text.split()) >= 4 else 0.6,
                 lexical_intensity=round(float(np.clip(np.abs(z[:2]).max() / 2, 0, 1)), 3))
    raw = dict(zip(["arousal", "dominance", "valence"], v.tolist()))
    row = dict(start=start, end=end, n_words=len(text.split()), voice_raw=raw, words=words, prosody=p)
    return fuse_utterances([row], cfg)[0]["status"] == "incongruent"


def scored(name, d, a, c, old, workers):
    """Scores are kept in the work folder, so choosing the clips again does not repeat them."""
    cache = os.path.join(a.work, name + "_judged.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    z = word_z(d.text.tolist(), a.text, a.text_model, workers)
    w = word_tone(z, c)
    d = d.assign(lean=w[:, 2] - w[:, 0])
    k = d.lean.abs() >= 0.5
    d, z = d[k].reset_index(drop=True), z[k.values]
    with ProcessPoolExecutor(workers, initializer=start, initargs=(a.voice,)) as ex:
        got = list(ex.map(voice, d.audio, chunksize=8))
    t = np.stack([g[1] for g in got])
    d = d.assign(score=-(t[:, 2] - t[:, 0]) * d.lean, unhappy=t[:, 0], neutral=t[:, 1], happy=t[:, 2],
                 reliability=[voice_reliability(p, e - s) for _, _, p, s, e in got],
                 old_flag=[int(version_2(v, p, s, e, zz, x, old)) for (v, _, p, s, e), zz, x in zip(got, z, d.text)])
    d["clear"] = (d.reliability >= c["min_reliability"]) & (d.text.str.split().str.len() >= c["min_words"])
    d.to_parquet(cache)
    return d


def clips(a):
    c = json.load(open(a.tone))
    old = FusionConfig.from_dict(json.load(open(os.path.join(os.path.dirname(a.tone), "calibration.json"))))
    rng = np.random.default_rng(20261222)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    d = scored("ami", pd.read_parquet(os.path.join(a.work, "ami_words.parquet")), a, c, old, workers)
    d["flag"] = d.clear & (d.score >= c["mismatch"])
    print(f"{len(d)} everyday lines with emotional words, {d.speaker.nunique()} speakers, {1 - d.clear.mean():.3f} too unclear to judge; new model flags {d.flag.mean():.3f}, "
          f"previous version {d.old_flag.mean():.3f}; score quantiles {d.score.quantile([.01, .1, .5, .9, .99]).round(2).tolist()}", flush=True)
    # The transcript is shown beside the clip, so only lines Whisper heard correctly are used.
    d = d[d.clear & (d.wer <= a.max_wer) & ~d.text.str.contains(HARD)]
    d = d.iloc[rng.permutation(len(d))]
    picks = d[d.flag].groupby("speaker").head(a.per_speaker).head(a.n)
    rest, used, rand = d[~d.flag], set(), []
    n_spk = {}
    for r in picks.itertuples():
        q = rest[(np.sign(rest.lean) == np.sign(r.lean)) & ((rest.dur - r.dur).abs() <= 0.8)]
        q = q[[i not in used and n_spk.get(s, 0) < a.per_speaker for i, s in zip(q.index, q.speaker)]]
        i = q.index[0]; used.add(i); n_spk[rest.speaker[i]] = n_spk.get(rest.speaker[i], 0) + 1; rand.append(i)
    k = scored("known", pd.read_parquet(a.known), a, c, old, workers)
    k = k[k.clear & ~k.text.str.contains(HARD)]
    k["v"] = np.where(k.voice.eq("happy"), 1, -1)
    k = k[(np.sign(k.lean) == k.words) & (k.voice.isin(["happy", "angry"])) & ((k.happy - k.unhappy) * k.v > 0.9) & (k.lean.abs() > 0.9)]
    k = k.iloc[rng.permutation(len(k))]
    k["truth"] = np.where(k.v == k.words, "fits", "off")
    k = k.drop_duplicates(["truth", "voice", "speaker"]).groupby(["truth", "voice"]).head(a.known_n // 4)
    rows = []

    def put(r, kind, seq, source, truth=None, why=None):
        x = read(r.audio)
        level = np.sqrt(np.mean(x ** 2)) + 1e-9
        x = x * min(10 ** (-23 / 20) / level, 0.95 / (np.abs(x).max() + 1e-9))
        i = "c" + secrets.token_hex(6)
        sf.write(os.path.join(a.out, i + ".mp3"), x, SR, format="MP3")
        rows.append((i, seq, kind, truth, why, round(float(r.score), 4), int(r.old_flag), r.text.strip(), source))
    os.makedirs(a.out, exist_ok=True)
    for f in glob.glob(os.path.join(a.out, "c*.mp3")):
        os.remove(f)
    for s, r in enumerate(picks.itertuples()):
        put(r, "pick", s, "AMI Meeting Corpus, CC BY 4.0")
    for s, r in enumerate(d.loc[rand].itertuples()):
        put(r, "random", s, "AMI Meeting Corpus, CC BY 4.0")
    for s, r in enumerate(k.itertuples()):
        w, v = ("positive" if r.words > 0 else "negative"), ("happy" if r.v > 0 else "angry")
        why = f"The words are {w} and the voice sounds {v}, so they fit." if r.truth == "fits" else f"The words are {w}, but the voice sounds {v}."
        put(r, "known", s, "CREMA-ASIS (synthetic speech), ODbL", r.truth, why)
    q = lambda v: "NULL" if v is None else str(v) if isinstance(v, (int, float)) else "'" + v.replace("'", "''") + "'"  # noqa: E731
    with open(os.path.join(a.key), "w") as f:
        for r in rows:
            f.write("INSERT OR IGNORE INTO clips(id,seq,kind,truth,why,score,old_flag,text,source) VALUES(" + ",".join(map(q, r)) + ");\n")
    t = pd.DataFrame(rows, columns="id seq kind truth why score old text source".split())
    print(t.groupby("kind").agg(n=("id", "size"), old=("old", "mean"), score=("score", "median")))
    print("speakers: picks", picks.speaker.nunique(), "random", d.loc[rand].speaker.nunique())
    print("seconds: picks", picks.dur.mean().round(2), "random", d.loc[rand].dur.mean().round(2))
    print(k.groupby(["truth", "voice"]).size())
    for kind in ("known", "pick", "random"):
        print(kind, t[t.kind == kind][["truth", "score", "old", "text"]].head(16).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["words", "clips"])
    for k in ("ami", "whisper", "work", "voice", "text", "text-model", "known", "tone", "out", "key"):
        ap.add_argument("--" + k)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--known-n", type=int, default=16)
    ap.add_argument("--max-wer", type=float, default=0.15)
    ap.add_argument("--per-speaker", type=int, default=4)
    a = ap.parse_args()
    {"words": words, "clips": clips}[a.step](a)
