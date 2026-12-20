"""
Export the fine-tuned RoBERTa words model to ONNX and measure every compression variant.

Graph: input_ids, attention_mask (int64 [batch, length]) -> vad (float32 [batch, 3]) raw z-scores,
in the training order [valence, arousal, dominance]. Masked mean pooling and the trained head are
inside the graph. The app maps z to a score with clip(0.5 + 0.18 * z, 0, 1).

Variants (all keep float32 inputs and outputs):
  fp32            reference export
  fp16            all weights and compute in float16
  int8_dyn        dynamic int8 on every MatMul/Gemm, per-tensor (the setting that failed before)
  int8_dyn_pc     same, per-channel weight scales
  int8_dyn_sel    per-channel, skipping the FFN down-projections and the head, where RoBERTa's
                  activation outliers live, plus int8 embeddings
  q4              weight-only 4-bit MatMulNBits (block 32), activations stay float
  q4_emb8         q4 plus int8 embedding table (weight-only)
  q8              weight-only 8-bit MatMulNBits, if this ONNX Runtime supports it

Every variant is scored on the EmoBank dev and test splits against PyTorch (float32, CPU).
  python export_text.py --model runs/text-vad-roberta --emobank data/emobank/emobank.csv --out export/text
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

DIMS = ["valence", "arousal", "dominance"]


class TextVAD(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.enc = AutoModel.from_pretrained(path, attn_implementation="eager")
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.enc.config.hidden_size, 3))
        self.head.load_state_dict(torch.load(os.path.join(path, "vad_head.pt"), map_location="cpu", weights_only=True))

    def forward(self, input_ids, attention_mask):
        x = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        return self.head((x * m).sum(1) / m.sum(1).clamp(min=1))


def ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return float(2 * ((a - ma) * (b - mb)).mean() / (a.var() + b.var() + (ma - mb) ** 2 + 1e-12))


def compare(pred, ref):
    d = pred - ref
    out = {"max_abs": float(np.abs(d).max()), "mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d ** 2).mean())),
           "max_abs_score_units": float(np.abs(d).max() * 0.18)}
    for k, dim in enumerate(DIMS):
        out[dim] = {"max_abs": float(np.abs(d[:, k]).max()), "mae": float(np.abs(d[:, k]).mean()),
                    "pearson_vs_pytorch": float(np.corrcoef(pred[:, k], ref[:, k])[0, 1]),
                    "ccc_vs_pytorch": ccc(pred[:, k], ref[:, k])}
    return out


def gold_ccc(pred, df, scale):
    res = {}
    for k, d in enumerate(DIMS):
        col = {"valence": "V", "arousal": "A", "dominance": "D"}[d]
        g = ((df[col].values - 1) / 4 - scale[d]["mean01"]) / scale[d]["std01"]
        res[d] = ccc(pred[:, k], g)
    return res


def make_variants(fp32, out_dir):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnx
    paths = {"fp32": fp32}
    # fp16
    from onnxconverter_common import float16
    m = onnx.load(fp32)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    p = os.path.join(out_dir, "text_fp16.onnx"); onnx.save(m16, p); paths["fp16"] = p
    # dynamic int8 variants
    names = [n.name for n in onnx.load(fp32).graph.node]
    ffn_down = [n for n in names if "/output/dense/" in n and "/attention/" not in n]
    head = [n for n in names if n.startswith("/head")]
    for key, kw in {
        "int8_dyn": dict(per_channel=False, op_types_to_quantize=["MatMul", "Gemm"]),
        "int8_dyn_pc": dict(per_channel=True, op_types_to_quantize=["MatMul", "Gemm"]),
        "int8_dyn_sel": dict(per_channel=True, op_types_to_quantize=["MatMul", "Gemm", "Gather"],
                             nodes_to_exclude=ffn_down + head),
    }.items():
        p = os.path.join(out_dir, f"text_{key}.onnx")
        quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, **kw)
        paths[key] = p
    # weight-only MatMulNBits
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer as Q
    for bits, key in ((4, "q4"), (8, "q8")):
        try:
            kwargs = dict(block_size=32, is_symmetric=True)
            if bits != 4:
                kwargs["bits"] = bits
            q = Q(onnx.load(fp32), **kwargs)
            q.process()
            p = os.path.join(out_dir, f"text_{key}.onnx")
            q.model.save_model_to_file(p, use_external_data_format=False)
            paths[key] = p
        except Exception as e:  # noqa: BLE001
            print(f"{key}: not available ({type(e).__name__}: {e})", flush=True)
    if "q4" in paths:
        p = os.path.join(out_dir, "text_q4_emb8.onnx")
        quantize_dynamic(paths["q4"], p, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
        paths["q4_emb8"] = p
    return paths


def run_onnx(path, enc_list, threads):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0]
                           for e in enc_list])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    meta = json.load(open(os.path.join(a.model, "speechably_text_vad.json")))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = TextVAD(a.model).eval()

    fp32 = os.path.join(a.out, "text_fp32.onnx")
    ex = tok(["I am thrilled to be here today.", "No."], padding=True, return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        torch.onnx.export(model, (ex["input_ids"], ex["attention_mask"]), fp32, input_names=["input_ids", "attention_mask"],
                          output_names=["vad"], dynamic_axes={"input_ids": {0: "batch", 1: "length"},
                                                              "attention_mask": {0: "batch", 1: "length"},
                                                              "vad": {0: "batch"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    paths = make_variants(fp32, a.out)

    df = pd.read_csv(a.emobank).dropna(subset=["text"])
    df["text"] = df.text.astype(str)
    report = {"model": meta["base"], "dims": DIMS, "max_len": meta["max_len"], "variants": {}}
    for split in ("dev", "test"):
        s = df[df.split == split].reset_index(drop=True)
        # one sentence per run, as the browser worker does ([1, length], no padding)
        enc = [{k: v.numpy() for k, v in tok(t, truncation=True, max_length=meta["max_len"], return_tensors="pt",
                                              return_token_type_ids=False).items()} for t in s.text]
        with torch.no_grad():
            ref = np.concatenate([model(torch.from_numpy(e["input_ids"]), torch.from_numpy(e["attention_mask"])).numpy()
                                  for e in enc])
        pd.DataFrame({"id": s.id, **{f"pt_z_{d}": ref[:, k] for k, d in enumerate(DIMS)}}).to_csv(
            os.path.join(a.out, f"preds_{split}_pytorch.csv"), index=False)
        for key, p in paths.items():
            t0 = time.time()
            pred = run_onnx(p, enc, a.threads)
            el = time.time() - t0
            pd.DataFrame({"id": s.id, **{f"z_{d}": pred[:, k] for k, d in enumerate(DIMS)}}).to_csv(
                os.path.join(a.out, f"preds_{split}_{key}.csv"), index=False)
            v = report["variants"].setdefault(key, {"file": os.path.basename(p), "bytes": os.path.getsize(p)})
            v[split] = {"vs_pytorch": compare(pred, ref), "ccc_vs_gold": gold_ccc(pred, s, meta["scale"]),
                        "seconds_per_sentence": el / len(enc)}
            if split == "test":
                print(f"{key:13s} {os.path.getsize(p)/2**20:7.1f} MiB  max|dz| {v[split]['vs_pytorch']['max_abs']:.4f}  "
                      f"MAE {v[split]['vs_pytorch']['mae']:.5f}  goldCCC V/A/D "
                      + "/".join(f"{v[split]['ccc_vs_gold'][d]:.3f}" for d in DIMS), flush=True)
        report.setdefault("pytorch_ccc_vs_gold", {})[split] = gold_ccc(ref, s, meta["scale"])
    json.dump(report, open(os.path.join(a.out, "text_report.json"), "w"), indent=2)
    print("pytorch gold CCC test", report["pytorch_ccc_vs_gold"]["test"])


if __name__ == "__main__":
    main()
