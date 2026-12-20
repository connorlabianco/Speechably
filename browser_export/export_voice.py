"""
Export the complete WavLM voice model (3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes @00d0e12)
to ONNX, with the model's own input normalisation, WavLM-large, attentive statistics pooling and the
regression head in one graph.

  audio  float32 [1, samples]  mono 16 kHz PCM in [-1, 1]
  vad    float32 [1, 3]        raw scores in the model's order [arousal, dominance, valence]

Why the pooling is rewritten: the original AttentiveStatisticsPooling turns the mask into Python
ints (`.int().tolist()`) and loops over the batch, which freezes the sequence length during tracing.
For one utterance with a full mask its length rule, floor((samples-1)/320)+1, is never shorter than
WavLM's real frame count, so it always keeps every frame. The rewrite pools over all frames with
tensor ops, which is the same computation with a dynamic length; the script checks this against the
original model on real speech of several lengths before exporting.

Variants: fp32, fp16 (float16 weights and compute), int8_dyn_pc (dynamic int8, per-channel, MatMul
only; the convolutional feature encoder stays float), q4 / q8 (weight-only MatMulNBits).
  python export_voice.py --manifest data/cremad/manifest.csv --out export/voice
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForAudioClassification

MODEL = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
REVISION = "00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9"


class VoiceVAD(nn.Module):
    def __init__(self, ser):
        super().__init__()
        cfg = ser.config
        self.register_buffer("mean", torch.tensor(float(cfg.mean)))
        self.register_buffer("std", torch.tensor(float(cfg.std)))
        self.ssl = ser.ssl_model
        self.sap_linear = ser.pool_model.sap_linear
        self.attention = ser.pool_model.attention
        self.reg = ser.ser_model

    def forward(self, audio):
        x = (audio - self.mean) / (self.std + 1e-6)
        h = self.ssl(x).last_hidden_state                       # [1, frames, 1024]
        a = torch.tanh(self.sap_linear(h))
        w = F.softmax(torch.matmul(a, self.attention).squeeze(-1), dim=1).unsqueeze(-1)
        mu = torch.sum(h * w, dim=1)
        rh = torch.sqrt((torch.sum((h ** 2) * w, dim=1) - mu ** 2).clamp(min=1e-5))
        return self.reg(torch.cat((mu, rh), 1))


def load_original():
    m = AutoModelForAudioClassification.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True).eval()
    conv = m.ssl_model.encoder.pos_conv_embed.conv
    try:  # bake weight_norm into a plain weight so the graph has no parametrisation ops
        torch.nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    except Exception:  # noqa: BLE001
        try:
            torch.nn.utils.remove_weight_norm(conv)
        except Exception:  # noqa: BLE001
            pass
    return m


def real_clips(manifest, n, seed=0):
    df = pd.read_csv(manifest)
    df = df[df.split == "calib"].sample(n=n, random_state=seed)
    out = []
    for p in df.path:
        x, sr = sf.read(p, dtype="float32")
        out.append(x if x.ndim == 1 else x.mean(1))
    return out


def lengths_from(clips, seconds):
    """Join real clips to reach each target length (real speech, not noise)."""
    cat = np.concatenate(clips)
    return {s: cat[: int(s * 16000)] for s in seconds if len(cat) >= int(s * 16000)}


def variants(fp32, out):
    import onnx
    from onnxconverter_common import float16
    from onnxruntime.quantization import QuantType, quantize_dynamic
    paths = {"fp32": fp32}
    m16 = float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True)
    p = os.path.join(out, "voice_fp16.onnx"); onnx.save(m16, p); paths["fp16"] = p
    p = os.path.join(out, "voice_int8_dyn_pc.onnx")
    quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    paths["int8_dyn_pc"] = p
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer as Q
    for bits, key in ((4, "q4"), (8, "q8")):
        try:
            kw = dict(block_size=32, is_symmetric=True)
            if bits != 4:
                kw["bits"] = bits
            q = Q(onnx.load(fp32), **kw); q.process()
            p = os.path.join(out, f"voice_{key}.onnx")
            q.model.save_model_to_file(p, use_external_data_format=False); paths[key] = p
        except Exception as e:  # noqa: BLE001
            print(f"{key}: not available ({type(e).__name__}: {e})", flush=True)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    ser = load_original()
    dims = [ser.config.id2label[i].lower() for i in range(3)]
    wrap = VoiceVAD(ser).eval()
    clips = real_clips(a.manifest, 40)
    tests = lengths_from(clips, [0.8, 1.6, 2.5, 4.0, 7.3, 10.0, 30.0, 60.0])
    report = {"model": MODEL, "revision": REVISION, "dims": dims, "mean": float(ser.config.mean),
              "std": float(ser.config.std), "checks": {}}

    # 1) the rewrite equals the original model (original call: normalised audio + all-ones mask)
    with torch.no_grad():
        diffs = {}
        for s, x in list(tests.items())[:6]:
            t = torch.from_numpy(x)[None]
            orig = ser((t - ser.config.mean) / (ser.config.std + 1e-6), torch.ones_like(t)).numpy()
            new = wrap(t).numpy()
            diffs[str(s)] = float(np.abs(orig - new).max())
    report["checks"]["rewrite_vs_original_max_abs"] = diffs
    print("rewrite vs original:", diffs, flush=True)
    assert max(diffs.values()) < 1e-4, diffs

    # 2) export once at 3 s with a dynamic length axis
    fp32 = os.path.join(a.out, "voice_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(wrap, (torch.from_numpy(tests[2.5])[None],), fp32, input_names=["audio"], output_names=["vad"],
                          dynamic_axes={"audio": {1: "samples"}}, opset_version=17, do_constant_folding=True,
                          dynamo=False)
    paths = variants(fp32, a.out)

    # 3) every variant vs PyTorch at every length (real speech), and on 40 real clips
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    with torch.no_grad():
        ref_len = {s: wrap(torch.from_numpy(x)[None]).numpy()[0] for s, x in tests.items()}
        ref_clip = np.stack([wrap(torch.from_numpy(x)[None]).numpy()[0] for x in clips])
    for key, p in paths.items():
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        by_len = {str(k): float(np.abs(s.run(None, {"audio": x[None]})[0][0] - ref_len[k]).max()) for k, x in tests.items()}
        pc = np.stack([s.run(None, {"audio": x[None]})[0][0] for x in clips])
        d = pc - ref_clip
        report["checks"][key] = {"file": os.path.basename(p), "bytes": os.path.getsize(p),
                                 "max_abs_by_length_s": by_len,
                                 "clips_40": {"max_abs": float(np.abs(d).max()), "mae": float(np.abs(d).mean()),
                                              "per_dim_max_abs": dict(zip(dims, map(float, np.abs(d).max(0))))}}
        print(f"{key:12s} {os.path.getsize(p)/2**20:8.1f} MiB  clips max|d| {np.abs(d).max():.4f}  "
              f"by length {by_len}", flush=True)
    json.dump(report, open(os.path.join(a.out, "voice_export_report.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
