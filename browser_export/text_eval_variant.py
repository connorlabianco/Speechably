"""
Score one text ONNX variant on EmoBank dev and test against the fp32 graph, as text_quant_study.py does.
  python text_eval_variant.py --model runs/text-vad-roberta --emobank data/emobank/emobank.csv --dir export/text --name q8
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import text_quant_study as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.model, "speechably_text_vad.json")))
    tok = AutoTokenizer.from_pretrained(a.model)
    eb = pd.read_csv(a.emobank).dropna(subset=["text"])
    path = os.path.join(a.dir, f"text_{a.name}.onnx")
    r = {"file": os.path.basename(path), "bytes": os.path.getsize(path)}
    for sp in ("dev", "test"):
        s = eb[eb.split == sp]
        gold = np.column_stack([((s[c].values - 1) / 4 - meta["scale"][d]["mean01"]) / meta["scale"][d]["std01"]
                                for c, d in zip("VAD", T.DIMS)])
        enc = T.encode(tok, s.text.astype(str).tolist(), meta["max_len"])
        ref, _ = T.run(os.path.join(a.dir, "text_fp32.onnx"), enc)
        pred, sec = T.run(path, enc)
        r[sp] = {**T.score(pred, ref, gold), "sec_per_sentence_8threads": sec}
        pd.DataFrame(pred, columns=[f"z_{d}" for d in T.DIMS]).assign(id=s.id.values)[
            ["id"] + [f"z_{d}" for d in T.DIMS]].to_csv(os.path.join(a.dir, f"preds_{sp}_{a.name}.csv"), index=False)
    rep_path = os.path.join(a.dir, "text_quant_study.json")
    rep = json.load(open(rep_path))
    rep["variants"][a.name] = r
    json.dump(rep, open(rep_path, "w"), indent=2)
    print(a.name, round(r["bytes"] / 2 ** 20, 1), "MiB  dev MAE", round(r["dev"]["mae_z"], 4), "max", round(r["dev"]["max_abs_z"], 4),
          " test MAE", round(r["test"]["mae_z"], 4), "max", round(r["test"]["max_abs_z"], 4),
          " test gold CCC", {k: round(v, 3) for k, v in r["test"]["ccc_vs_gold"].items()}, flush=True)


if __name__ == "__main__":
    main()
