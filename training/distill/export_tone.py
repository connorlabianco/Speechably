"""
Export the fast voice model with the three-way tone head to ONNX, for the browser pack.

  audio  float32 [1, samples]  mono 16 kHz PCM in [-1, 1]
  vad    float32 [1, 3]        raw scores [arousal, dominance, valence], unchanged from export_student.py
  tone   float32 [1, 3]        P(unhappy), P(neutral), P(happy)

Tone reads the time average of three groups of middle layers (hidden states 5-6, 7-8 and 9-10 of 12),
which hold more about how a line is said than the last layer does. Three small networks that differ
only in their random start each give three probabilities, and the graph returns their mean.

  python export_tone.py --ckpt runs/voice-student/best.pt --head runs/tone/head.npz --base <wavlm-base-plus> \
      --manifest data/cremad/manifest.csv --out export/tone
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "browser_export")]
from export_voice import lengths_from, load_original, real_clips  # noqa: E402
from quantize_q4_all import gemm_to_matmul  # noqa: E402
from text_quant_study import w8_qdq  # noqa: E402
from train_student import Student  # noqa: E402

GROUPS = [(5, 6), (7, 8), (9, 10)]


class WithTone(nn.Module):
    def __init__(self, student, head):
        super().__init__()
        self.s = student
        for k in ("mu", "sd", "W1", "b1", "W2", "b2"):        # each [3 networks, ...]
            self.register_buffer(k, torch.tensor(np.asarray(head[k]), dtype=torch.float32))

    def forward(self, audio):
        s = self.s
        o = s.ssl((audio - s.mean) / (s.std + 1e-6), output_hidden_states=True)
        h = o.last_hidden_state
        w = F.softmax(torch.matmul(torch.tanh(s.sap_linear(h)), s.attention).squeeze(-1), dim=1).unsqueeze(-1)
        mu = torch.sum(h * w, dim=1)
        rh = torch.sqrt((torch.sum((h ** 2) * w, dim=1) - mu ** 2).clamp(min=1e-5))
        vad = s.reg(s.proj(torch.cat((mu, rh), 1)))
        x = torch.cat([sum(o.hidden_states[i].mean(1) for i in range(a, b + 1)) / (b - a + 1) for a, b in GROUPS], 1)
        p = [torch.softmax(F.linear(F.gelu(F.linear((x - self.mu[k]) / self.sd[k], self.W1[k], self.b1[k])),
                                    self.W2[k], self.b2[k]), 1) for k in range(len(self.mu))]
        return vad, sum(p) / len(p)


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "head", "base", "manifest", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    student = Student(a.base, load_original())
    student.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    conv = student.ssl.encoder.pos_conv_embed.conv
    try:
        torch.nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    except Exception:  # noqa: BLE001
        torch.nn.utils.remove_weight_norm(conv)
    model = WithTone(student, np.load(a.head)).eval()
    clips = real_clips(a.manifest, 40)
    tests = lengths_from(clips, [0.8, 1.6, 2.5, 4.0, 7.3, 10.0])
    both = lambda x: np.concatenate([t.numpy()[0] for t in model(torch.from_numpy(x)[None])])  # noqa: E731
    fp32 = os.path.join(a.out, "tone_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.from_numpy(tests[2.5])[None],), fp32, input_names=["audio"],
                          output_names=["vad", "tone"], dynamic_axes={"audio": {1: "samples"}}, opset_version=17,
                          do_constant_folding=True, dynamo=False)
        ref_len, ref = {s: both(x) for s, x in tests.items()}, np.stack([both(x) for x in clips])
    m = onnx.load(fp32)
    w8 = os.path.join(a.out, "tone_w8.onnx")
    onnx.save(w8_qdq(onnx.load_from_string(m.SerializeToString())), w8)
    gemm_to_matmul(m, "attention.out_proj")
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    q = Q(m, block_size=32, is_symmetric=True); q.process()
    q4 = os.path.join(a.out, "tone_q4.onnx")
    q.model.save_model_to_file(q4, use_external_data_format=False)

    import onnxruntime as ort
    report = {}
    for key, p in {"fp32": fp32, "w8": w8, "q4": q4}.items():
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        run = lambda x: np.concatenate([y[0] for y in s.run(["vad", "tone"], {"audio": x[None]})])  # noqa: E731,B023
        d = np.abs(np.stack([run(x) for x in clips]) - ref)
        report[key] = {"bytes": os.path.getsize(p), "vad_max_abs": float(d[:, :3].max()), "tone_max_abs": float(d[:, 3:].max()),
                       "tone_mean_abs": float(d[:, 3:].mean()),
                       "by_length_max_abs": {str(k): float(np.abs(run(x) - ref_len[k]).max()) for k, x in tests.items()}}
        print(key, json.dumps(report[key]), flush=True)
    assert max(report["fp32"]["vad_max_abs"], report["fp32"]["tone_max_abs"]) < 1e-3
    json.dump(report, open(os.path.join(a.out, "tone_export_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
