"""
Why the quantised text model drifts, and a quantisation that does not.

The earlier export failed its own check ("text max error 0.361 ... Check quantization drift"): dynamic
int8 quantises activations per tensor, and RoBERTa's hidden states have a few outlier channels, so
every activation in a layer shares one coarse scale. Weight-only 4-bit drifts too. This script
  1) scans per-layer sensitivity on the dev split only (one group of linear layers at a time),
  2) builds weight-only int8 (per output channel, symmetric, QDQ: activations stay float), with the
     embedding table int8 per row,
  3) builds a mixed variant: q4 everywhere except the groups the dev scan ranks most sensitive, which
     stay int8 weight-only,
and scores every variant on dev and test against the PyTorch-equivalent fp32 graph.
Choices are made on dev; test is only reported.

  python text_quant_study.py --model runs/text-vad-roberta --emobank data/emobank/emobank.csv --dir export/text
"""
import argparse
import json
import os
import re
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import helper, numpy_helper
from transformers import AutoTokenizer

DIMS = ("valence", "arousal", "dominance")


def ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return float(2 * ((a - ma) * (b - mb)).mean() / (a.var() + b.var() + (ma - mb) ** 2 + 1e-12))


def weight_consumers(model):
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for n in model.graph.node:
        if n.op_type in ("MatMul", "Gemm") and len(n.input) > 1 and n.input[1] in inits:
            tb = any(a.name == "transB" and a.i == 1 for a in n.attribute)
            out.append((n, n.input[1], 0 if (n.op_type == "Gemm" and tb) else 1))
        elif n.op_type == "Gather" and n.input[0] in inits and len(inits[n.input[0]].dims) == 2:
            out.append((n, n.input[0], 0))
    return out, inits


def group_of(name):
    m = re.search(r"layer\.(\d+)[./](attention[./]self|attention[./]output|intermediate|output)", name)
    if m:
        kind = {"attention.self": "qkv", "attention.output": "attn_out", "intermediate": "ffn_in",
                "output": "ffn_out"}[m.group(2).replace("/", ".")]
        return f"L{int(m.group(1)):02d}.{kind}"
    if "embeddings" in name:
        return "embeddings"
    if "head" in name:
        return "head"
    return "other"


def resolve_names(model):
    """MatMul weights are often anonymous (onnx::MatMul_123); name them by the node that uses them."""
    names = {}
    for n in model.graph.node:
        for x in n.input[1:2] if n.op_type in ("MatMul", "Gemm") else n.input[:1]:
            names[x] = n.name + "|" + x
    return names


def w8_qdq(model, select=lambda g: True):
    """Weight-only int8, symmetric, per output channel (per row for embedding tables)."""
    cons, inits = weight_consumers(model)
    names = resolve_names(model)
    done = set()
    for n, w, axis in cons:
        if w in done or not select(group_of(names.get(w, w))):
            continue
        W = numpy_helper.to_array(inits[w]).astype(np.float32)
        red = tuple(i for i in range(W.ndim) if i != axis)
        s = np.maximum(np.abs(W).max(axis=red), 1e-12) / 127.0
        shape = [1] * W.ndim; shape[axis] = -1
        q = np.clip(np.round(W / s.reshape(shape)), -127, 127).astype(np.int8)
        g = model.graph
        g.initializer.remove(inits[w])
        g.initializer.extend([numpy_helper.from_array(q, w + "_q"), numpy_helper.from_array(s.astype(np.float32), w + "_s"),
                              numpy_helper.from_array(np.zeros_like(s, dtype=np.int8), w + "_zp")])
        g.node.insert(0, helper.make_node("DequantizeLinear", [w + "_q", w + "_s", w + "_zp"], [w], axis=axis,
                                          name=w + "_DQ"))
        done.add(w)
    return model


def q4(model_path, out_path, exclude_nodes=(), block=32):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    q = Q(onnx.load(model_path), block_size=block, is_symmetric=True, nodes_to_exclude=list(exclude_nodes))
    q.process()
    q.model.save_model_to_file(out_path, use_external_data_format=False)


def encode(tok, texts, max_len):
    return [tok(t, truncation=True, max_length=max_len, return_tensors="np") for t in texts]


def run(path, enc, threads=8):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    # Fold the int8 weight DequantizeLinear nodes into float weights once, at load. Without this ORT
    # keeps them in the graph (to fuse QDQ pairs) and dequantizes every weight on every run (~8x slower).
    so.add_session_config_entry("session.disable_quant_qdq", "1")
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    out = np.stack([s.run(None, {"input_ids": e["input_ids"].astype(np.int64),
                                 "attention_mask": e["attention_mask"].astype(np.int64)})[0][0] for e in enc])
    return out, (time.perf_counter() - t0) / len(enc)


def score(pred, ref, gold):
    d = pred - ref
    return {"max_abs_z": float(np.abs(d).max()), "mae_z": float(np.abs(d).mean()),
            "max_abs_app_score": float(np.abs(d).max() * 0.18),
            "ccc_vs_fp32": {k: ccc(pred[:, i], ref[:, i]) for i, k in enumerate(DIMS)},
            "ccc_vs_gold": {k: ccc(pred[:, i], gold[:, i]) for i, k in enumerate(DIMS)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--scan-n", type=int, default=300)
    ap.add_argument("--keep-sensitive", type=int, default=6)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.model, "speechably_text_vad.json")))
    tok = AutoTokenizer.from_pretrained(a.model)
    eb = pd.read_csv(a.emobank).dropna(subset=["text"])   # same rows as export_text.py
    fp32 = os.path.join(a.dir, "text_fp32.onnx")
    data = {}
    for split in ("dev", "test"):
        s = eb[eb.split == split]
        gold = np.column_stack([((s[c].values - 1) / 4 - meta["scale"][d]["mean01"]) / meta["scale"][d]["std01"]
                                for c, d in zip("VAD", DIMS)])
        data[split] = (encode(tok, s.text.fillna("").astype(str).tolist(), meta["max_len"]), gold)
    ref = {sp: run(fp32, data[sp][0])[0] for sp in data}
    report = {"variants": {}, "scan_dev_n": a.scan_n}

    # 1) per-group sensitivity, q4 one group at a time, dev subset only
    base = onnx.load(fp32)
    names = resolve_names(base)
    cons, _ = weight_consumers(base)
    groups = {}
    for n, w, _ax in cons:
        if n.op_type == "MatMul":
            groups.setdefault(group_of(names.get(w, w)), []).append(n.name)
    all_mm = [n for g in groups.values() for n in g]
    enc_scan = data["dev"][0][: a.scan_n]; ref_scan = ref["dev"][: a.scan_n]
    tmp = os.path.join(a.dir, "_scan.onnx")
    scan = {}
    for g, nodes in sorted(groups.items()):
        q4(fp32, tmp, exclude_nodes=[n for n in all_mm if n not in nodes])
        p, _ = run(tmp, enc_scan)
        scan[g] = float(np.abs(p - ref_scan).mean())
        print(f"scan {g:14s} MAE z {scan[g]:.4f}", flush=True)
    os.remove(tmp)
    report["sensitivity_q4_one_group_dev_mae_z"] = scan
    ranked = sorted(scan, key=scan.get, reverse=True)

    # 2) weight-only int8 everywhere (QDQ), and 3) mixed q4 + int8 on the most sensitive groups
    builds = {}
    m = w8_qdq(onnx.load(fp32)); p = os.path.join(a.dir, "text_w8.onnx"); onnx.save(m, p); builds["w8"] = p
    keep = set(ranked[: a.keep_sensitive])
    report["mixed_keep_int8_groups"] = sorted(keep)
    p_q = os.path.join(a.dir, "_q4part.onnx")
    q4(fp32, p_q, exclude_nodes=[n for g in keep for n in groups[g]])
    m = w8_qdq(onnx.load(p_q), select=lambda g: g in keep or g == "embeddings" or g == "head")
    p = os.path.join(a.dir, "text_mixed.onnx"); onnx.save(m, p); builds["mixed"] = p
    os.remove(p_q)
    for name, path in builds.items():
        onnx.checker.check_model(path)
        r = {"file": os.path.basename(path), "bytes": os.path.getsize(path)}
        for sp in data:
            pred, sec = run(path, data[sp][0])
            r[sp] = {**score(pred, ref[sp], data[sp][1]), "sec_per_sentence_8threads": sec}
            pd.DataFrame(pred, columns=[f"z_{d}" for d in DIMS]).assign(
                id=eb[eb.split == sp].id.values)[["id"] + [f"z_{d}" for d in DIMS]].to_csv(
                os.path.join(a.dir, f"preds_{sp}_{name}.csv"), index=False)
        report["variants"][name] = r
        print(name, round(r["bytes"] / 2 ** 20, 1), "MiB  dev MAE", round(r["dev"]["mae_z"], 4), "max", round(r["dev"]["max_abs_z"], 4),
              " test MAE", round(r["test"]["mae_z"], 4), "max", round(r["test"]["max_abs_z"], 4),
              " test gold CCC", {k: round(v, 3) for k, v in r["test"]["ccc_vs_gold"].items()}, flush=True)
    report["fp32_ccc_vs_gold"] = {sp: {k: ccc(ref[sp][:, i], data[sp][1][:, i]) for i, k in enumerate(DIMS)} for sp in data}
    json.dump(report, open(os.path.join(a.dir, "text_quant_study.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
