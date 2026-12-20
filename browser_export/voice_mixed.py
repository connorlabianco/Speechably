"""
Mixed-precision voice model: 4-bit weights where the model tolerates them, 8-bit where it does not.

The 4-bit voice model (q4g) keeps the contradiction AUROC but changes the conflict *type* on ~7.5% of
flagged utterances, because types come from small residuals. This scans, on calibration speakers only,
how much 4-bit quantisation of each transformer layer alone moves the voice scores, then keeps the most
sensitive layers at int8 (weight-only, per channel, folded to float at load) and the rest at 4 bits.
  python voice_mixed.py --fp32 export/voice/voice_fp32.onnx --manifest data/cremad/manifest.csv --out export/voice --keep 4 8
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantize_q4_all import gemm_to_matmul  # noqa: E402
from text_quant_study import w8_qdq  # noqa: E402


def layer_of(name):
    m = re.search(r"layers\.(\d+)[./]", name)
    return int(m.group(1)) if m else None


def q4(model, exclude):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    q = Q(model, block_size=32, is_symmetric=True, nodes_to_exclude=list(exclude))
    q.process()
    return q.model.model


def matmuls(model):
    inits = {i.name for i in model.graph.initializer}
    return [n for n in model.graph.node if n.op_type == "MatMul" and len(n.input) > 1 and n.input[1] in inits]


def run(model_or_path, clips, threads=8):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    so.add_session_config_entry("session.disable_quant_qdq", "1")
    src = model_or_path if isinstance(model_or_path, str) else model_or_path.SerializeToString()
    s = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    return np.stack([np.clip(s.run(None, {"audio": x[None]})[0][0], 0, 1) for x in clips])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--keep", type=int, nargs="+", default=[4, 8])
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    cal = m[m.split == "calib"].sample(a.n, random_state=1)
    clips = []
    for p in cal.path:
        x, _ = sf.read(p, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
        clips.append(np.pad(x, (0, max(0, 8000 - len(x)))))
    base = onnx.load(a.fp32)
    print("Gemm -> MatMul:", gemm_to_matmul(base, "attention.out_proj"), flush=True)
    names = [n.name for n in matmuls(base)]
    layers = sorted({layer_of(n) for n in names if layer_of(n) is not None})
    ref = run(base, clips)
    scan = {}
    for L in layers:
        t = time.time()
        excl = [n for n in names if layer_of(n) != L]
        mdl = q4(onnx.load_from_string(base.SerializeToString()), excl)
        scan[L] = float(np.abs(run(mdl, clips) - ref).mean())
        print(f"layer {L:2d} q4 alone: MAE {scan[L]:.5f}  ({time.time() - t:.0f} s)", flush=True)
    ranked = sorted(scan, key=scan.get, reverse=True)
    report = {"calib_clips": a.n, "scan_mae_by_layer": scan, "ranked": ranked, "variants": {}}
    for k in a.keep:
        keep = set(ranked[:k])
        mdl = q4(onnx.load_from_string(base.SerializeToString()), [n for n in names if layer_of(n) in keep])
        mdl = w8_qdq(mdl, select=lambda g: True)        # only the excluded (still float) MatMuls remain to quantise
        path = os.path.join(a.out, f"voice_mix{k}.onnx")
        onnx.save(mdl, path)
        err = np.abs(run(path, clips) - ref)
        report["variants"][f"mix{k}"] = {"keep_int8_layers": sorted(keep), "bytes": os.path.getsize(path),
                                         "calib_mae": float(err.mean()), "calib_max": float(err.max())}
        print(f"mix{k}: int8 layers {sorted(keep)}  {os.path.getsize(path) / 2**20:.1f} MiB  calib MAE {err.mean():.5f}", flush=True)
    json.dump(report, open(os.path.join(a.out, "voice_mixed_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
