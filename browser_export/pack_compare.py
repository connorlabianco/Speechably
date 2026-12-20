"""
Compare what the browser pack produced under ORT Web (pack_verify.mjs output) with Python
onnxruntime on the same model file and with the original PyTorch models, on the fixture inputs.
  python pack_compare.py --root . --verify export/pack_verify.json --out export/pack_verify_summary.json
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
ORDER = ["arousal", "dominance", "valence"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--verify", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v = json.load(open(a.verify))
    t = json.load(open(os.path.join(a.root, "fixtures", "expected", "text.json")))
    info = json.load(open(os.path.join(a.root, "export", "pack_info.json")))
    assert v["text"]["sha256"] == info["text"]["sha256"] and v["voice"]["sha256"] == info["voice"]["sha256"]
    dims = t["dims"]
    dz_ort = [max(abs(x - s["onnx_z"]["w8"][d]) for x, d in zip(w["z"], dims)) for s, w in zip(t["sentences"], v["text"]["sentences"])]
    dz_pt = [max(abs(x - s["pytorch_z"][d]) for x, d in zip(w["z"], dims)) for s, w in zip(t["sentences"], v["text"]["sentences"])]
    so = ort.SessionOptions(); so.add_session_config_entry("session.disable_quant_qdq", "1")
    sess = ort.InferenceSession(os.path.join(a.root, "export", "voice", "voice_q4g.onnx"), so, providers=["CPUExecutionProvider"])
    from services.acoustic_model import AcousticModel
    pt = AcousticModel(); pt.load()
    rows = []
    for c in v["voice"]["clips"]:
        x, sr = sf.read(os.path.join(a.root, "fixtures", "audio", c["file"]), dtype="int16")
        x = (x.astype(np.float32) / 32768.0)[:160000]
        xp = np.pad(x, (0, max(0, 8000 - len(x))))
        y = sess.run(None, {"audio": xp[None]})[0][0]
        p = pt.predict(x)
        rows.append({"file": c["file"], "samples": c["samples"],
                     "max_abs_web_vs_python_ort": float(np.abs(np.array(c["raw"]) - y).max()),
                     "max_abs_web_vs_pytorch_clipped": float(max(abs(np.clip(r, 0, 1) - p[d]) for r, d in zip(c["raw"], ORDER)))})
    out = {"text": {"sentences": len(t["sentences"]),
                    "tokenizer_ids_match_with_manual_truncation": sum(w["ids_match_python"] for w in v["text"]["sentences"]),
                    "tokenizer_ids_match_with_builtin_truncation": sum(w["builtin_truncation_matches_python"] for w in v["text"]["sentences"]),
                    "max_abs_z_web_vs_python_ort": max(dz_ort), "max_abs_z_web_vs_pytorch": max(dz_pt)},
           "voice": {"clips": rows, "max_abs_web_vs_python_ort": max(r["max_abs_web_vs_python_ort"] for r in rows),
                     "max_abs_web_vs_pytorch_clipped": max(r["max_abs_web_vs_pytorch_clipped"] for r in rows)},
           "sha256": {"text": info["text"]["sha256"], "voice": info["voice"]["sha256"]}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in val.items() if kk != "clips"} for k, val in out.items()}, indent=1))


if __name__ == "__main__":
    main()
