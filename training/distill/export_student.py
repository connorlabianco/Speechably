"""
Export the distilled voice model (WavLM-base-plus student) to ONNX with the same contract as the
shipped voice graph, so the browser pack can swap it in without code changes:
  audio  float32 [1, samples]  mono 16 kHz PCM in [-1, 1]
  vad    float32 [1, 3]        raw scores [arousal, dominance, valence]
Writes fp32, w8 (int8 weights per output channel, folded to float at load) and q4 (MatMulNBits,
attention output projections included), each checked against PyTorch on real speech of several lengths.
  python export_student.py --ckpt runs/voice-student/best.pt --base <wavlm-base-plus> \
      --manifest data/cremad/manifest.csv --out export/student
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "browser_export"))
from export_voice import lengths_from, load_original, real_clips  # noqa: E402
from quantize_q4_all import gemm_to_matmul  # noqa: E402
from text_quant_study import w8_qdq  # noqa: E402
from train_student import Student  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    teacher = load_original()
    model = Student(a.base, teacher)
    del teacher
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    conv = model.ssl.encoder.pos_conv_embed.conv
    try:
        torch.nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    except Exception:  # noqa: BLE001
        torch.nn.utils.remove_weight_norm(conv)
    clips = real_clips(a.manifest, 40)
    tests = lengths_from(clips, [0.8, 1.6, 2.5, 4.0, 7.3, 10.0, 30.0])
    fp32 = os.path.join(a.out, "student_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.from_numpy(tests[2.5])[None],), fp32, input_names=["audio"], output_names=["vad"],
                          dynamic_axes={"audio": {1: "samples"}}, opset_version=17, do_constant_folding=True, dynamo=False)
        ref_len = {s: model(torch.from_numpy(x)[None]).numpy()[0] for s, x in tests.items()}
        ref_clip = np.stack([model(torch.from_numpy(x)[None]).numpy()[0] for x in clips])
    m = onnx.load(fp32)
    w8 = os.path.join(a.out, "student_w8.onnx")
    onnx.save(w8_qdq(onnx.load_from_string(m.SerializeToString())), w8)
    gemm_to_matmul(m, "attention.out_proj")
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    q = Q(m, block_size=32, is_symmetric=True); q.process()
    q4 = os.path.join(a.out, "student_q4.onnx")
    q.model.save_model_to_file(q4, use_external_data_format=False)

    import onnxruntime as ort
    report = {"ckpt": os.path.basename(a.ckpt), "variants": {}}
    for key, p in {"fp32": fp32, "w8": w8, "q4": q4}.items():
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        so.add_session_config_entry("session.disable_quant_qdq", "1")
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        by_len = {str(k): float(np.abs(s.run(None, {"audio": x[None]})[0][0] - ref_len[k]).max()) for k, x in tests.items()}
        d = np.stack([s.run(None, {"audio": x[None]})[0][0] for x in clips]) - ref_clip
        report["variants"][key] = {"bytes": os.path.getsize(p), "max_abs_by_length_s": by_len,
                                   "clips_40_max_abs": float(np.abs(d).max()), "clips_40_mae": float(np.abs(d).mean())}
        print(f"{key:5s} {os.path.getsize(p) / 2**20:7.1f} MiB  clips max|d| {np.abs(d).max():.4f}  by length {by_len}", flush=True)
    assert report["variants"]["fp32"]["clips_40_max_abs"] < 1e-3
    json.dump(report, open(os.path.join(a.out, "student_export_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
