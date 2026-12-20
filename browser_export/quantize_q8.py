"""
Weight-only 8-bit block quantisation (MatMulNBits bits=8, block 32, symmetric). Needs the newer ORT
quantiser (onnxruntime >= 1.23 with onnx_ir); the result is checked with ORT 1.22 / ORT Web 1.22.
  python quantize_q8.py --src export/text/text_fp32.onnx --dst export/text/text_q8.onnx [--gather]
"""
import argparse

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--gather", action="store_true", help="also quantise embedding tables (GatherBlockQuantized)")
    a = ap.parse_args()
    ops = ("MatMul", "Gather") if a.gather else ("MatMul",)
    q = Q(onnx.load(a.src), bits=8, block_size=a.block, is_symmetric=True, op_types_to_quantize=ops)
    q.process()
    q.model.save_model_to_file(a.dst, use_external_data_format=False)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
