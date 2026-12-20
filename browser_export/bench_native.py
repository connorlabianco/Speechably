"""
Native ONNX Runtime (Python, CPU) benchmark of one model at one thread count, in a fresh process so
peak RSS belongs to this model alone. Voice audio is scored the way the app does it: windows of at most
10 s, one after another; 10 s and 30 s single passes are also timed.

  python bench_native.py voice export/voice/voice_q4g.onnx export/bench_inputs/voice.json 4 out.json
  python bench_native.py text  export/text/text_w8.onnx   export/bench_inputs/text.json  4 out.json
"""
import json
import os
import resource
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf


def main():
    kind, model, inputs, threads, out = sys.argv[1:6]
    inp = json.load(open(inputs))
    t0 = time.perf_counter()
    so = ort.SessionOptions(); so.intra_op_num_threads = int(threads); so.inter_op_num_threads = 1
    so.add_session_config_entry("session.disable_quant_qdq", "1")   # fold int8 weight-only QDQ at load
    s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    res = {"kind": kind, "model": os.path.basename(model), "bytes": os.path.getsize(model), "threads": int(threads),
           "ort": ort.__version__, "init_ms": (time.perf_counter() - t0) * 1000, "items": {}, "sequences": {}}
    if kind == "voice":
        load = lambda p: sf.read(p, dtype="float32")[0]  # noqa: E731
        feeds = {os.path.basename(p): {"audio": load(p)[None]} for p in inp["wavs"]}
    else:
        feeds = {f"{len(ids)}_tokens": {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64)}
                 for ids in inp["token_ids"]}
    for name, f in feeds.items():
        times = []
        for _ in range(1 + inp.get("repeat", 3)):
            t1 = time.perf_counter(); s.run(None, f); times.append((time.perf_counter() - t1) * 1000)
        res["items"][name] = {"first_ms": times[0], "warm_ms_median": float(np.median(times[1:]))}
    for name, paths in inp.get("sequences", {}).items():
        wins = [{"audio": load(p)[None]} for p in paths]
        t1 = time.perf_counter()
        for w in wins:
            s.run(None, w)
        res["sequences"][name] = {"windows": len(wins), "total_ms": (time.perf_counter() - t1) * 1000}
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump(res, open(out, "w"), indent=1)
    print(kind, res["model"], threads, "init", round(res["init_ms"]), "ms", {k: round(v["warm_ms_median"]) for k, v in res["items"].items()},
          {k: round(v["total_ms"]) for k, v in res["sequences"].items()}, "RSS", round(res["peak_rss_mb"]), "MB", flush=True)


if __name__ == "__main__":
    main()
