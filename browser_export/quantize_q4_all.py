"""
Weight-only 4-bit quantisation (MatMulNBits, block 32, symmetric) that also covers the attention
output projections. WavLM's attention exports its out_proj as Gemm, which the MatMulNBits quantiser
skips, leaving ~100 MB of float weights. This rewrites the chosen Gemm nodes as MatMul + Add
(same maths: y = x W^T + b) and then quantises every MatMul.

  python quantize_q4_all.py --src export/voice/voice_fp32.onnx --dst export/voice/voice_q4g.onnx --gemm-pattern attention.out_proj
"""
import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper


def gemm_to_matmul(model, pattern):
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes, n_done = [], 0
    for n in g.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        w = n.input[1] if len(n.input) > 1 else ""
        if (n.op_type == "Gemm" and pattern in w and w in inits and attrs.get("transA", 0) == 0
                and attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0):
            W = numpy_helper.to_array(inits[w])
            Wt = W.T if attrs.get("transB", 0) else W
            name_t = w + "_T"
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(Wt), name_t))
            mm_out = n.output[0] + "_mm" if len(n.input) > 2 else n.output[0]
            new_nodes.append(helper.make_node("MatMul", [n.input[0], name_t], [mm_out], name=n.name + "_MatMul"))
            if len(n.input) > 2:
                new_nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_Add"))
            n_done += 1
        else:
            new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    used = {x for n in g.node for x in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--gemm-pattern", default="out_proj")
    ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    m = onnx.load(a.src)
    print("Gemm -> MatMul:", gemm_to_matmul(m, a.gemm_pattern))
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer as Q
    q = Q(m, block_size=a.block, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(a.dst, use_external_data_format=False)
    onnx.checker.check_model(a.dst)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
