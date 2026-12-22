"""
Build the browser pack: each ONNX model split into <=16 MiB parts (Cloudflare Pages allows 25 MiB per
asset), a manifest per model, and the text tokenizer.

  browser-pack/
    text.json   {"dims": [...], "maxLength": 128, "parts": [{"file", "bytes", "sha256"}, ...]}
    voice.json  {"dims": [...], "tones": ["unhappy", "neutral", "happy"], "parts": [...]}
    text-<first 16 hex of the part's sha256>.bin ...
    voice-<...>.bin ...
    tokenizer/  tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.json, merges.txt
    clips/      MP3s for the listening study (optional, from scripts/build_study_clips.py)
    SHA256SUMS

The loader fetches the parts in order, checks each part's sha256, and concatenates them into the ONNX
file's bytes. This script checks that the concatenation is byte-identical to the source model.

  python build_browser_pack.py --text export/text/text_w8.onnx --voice export/tone/tone_q4.onnx \
      --tokenizer runs/text-vad-roberta --out browser-pack [--clips work/clips/mp3]
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

CHUNK = 16 * 2 ** 20
TEXT_DIMS = ["valence", "arousal", "dominance"]      # text head order (speechably_text_vad.json "dims")
VOICE_DIMS = ["arousal", "dominance", "valence"]     # WavLM model config.id2label order
TONES = ["unhappy", "neutral", "happy"]              # the voice graph's "tone" output (training/distill/export_tone.py)
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def split(model, prefix, out):
    data = open(model, "rb").read()
    parts = []
    for i in range(0, len(data), CHUNK):
        b = data[i:i + CHUNK]
        h = sha(b)
        name = f"{prefix}-{h[:16]}.bin"
        with open(os.path.join(out, name), "wb") as f:
            f.write(b)
        parts.append({"file": name, "bytes": len(b), "sha256": h})
    joined = b"".join(open(os.path.join(out, p["file"]), "rb").read() for p in parts)
    assert joined == data and sha(joined) == sha(data), f"{prefix}: parts do not rebuild the model"
    assert all(p["bytes"] <= CHUNK for p in parts)
    return parts, {"source": os.path.basename(model), "bytes": len(data), "sha256": sha(data), "parts": len(parts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--clips", help="optional folder of study clips (MP3)")
    ap.add_argument("--tokenizer", required=True, help="folder with the text model's tokenizer files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in glob.glob(os.path.join(a.out, "*.bin")) + glob.glob(os.path.join(a.out, "*.json")):
        os.remove(f)
    tdir = os.path.join(a.out, "tokenizer")
    shutil.rmtree(tdir, ignore_errors=True); os.makedirs(tdir)
    for f in TOKENIZER_FILES:
        shutil.copy2(os.path.join(a.tokenizer, f), tdir)
    tparts, tinfo = split(a.text, "text", a.out)
    vparts, vinfo = split(a.voice, "voice", a.out)
    json.dump({"dims": TEXT_DIMS, "maxLength": a.max_length, "sha256": tinfo["sha256"], "parts": tparts}, open(os.path.join(a.out, "text.json"), "w"), indent=1)
    json.dump({"dims": VOICE_DIMS, "tones": TONES, "sha256": vinfo["sha256"], "parts": vparts}, open(os.path.join(a.out, "voice.json"), "w"), indent=1)
    cdir = os.path.join(a.out, "clips")
    shutil.rmtree(cdir, ignore_errors=True)
    if a.clips:
        shutil.copytree(a.clips, cdir, ignore=lambda d, names: [n for n in names if not n.endswith(".mp3")])
    sums = []
    for root, _, files in os.walk(a.out):
        for f in sorted(files):
            if f == "SHA256SUMS":
                continue
            p = os.path.join(root, f)
            sums.append(f"{sha(open(p, 'rb').read())}  {os.path.relpath(p, a.out)}")
    open(os.path.join(a.out, "SHA256SUMS"), "w").write("\n".join(sorted(sums, key=lambda s: s.split()[1])) + "\n")
    info = {"text": tinfo, "voice": vinfo, "chunk_bytes": CHUNK}
    if a.clips:
        info["clips"] = len(os.listdir(cdir))
    json.dump(info, open(os.path.join(a.out, "pack_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    main()
