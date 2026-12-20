"""
Collect every measured number into results/results.json and results/RESULTS.md. Nothing here is
typed in by hand: each value is read from a report another script wrote.

  python make_report.py --root . --out results
"""
import argparse
import glob
import gzip
import json
import os

V_ORDER = ["fp32", "fp16", "int8_dyn_pc", "q4", "q4g"]
T_ORDER = ["fp32", "fp16", "w8", "int8_dyn", "int8_dyn_pc", "int8_dyn_sel", "q4", "q4_emb8", "mixed"]


def gz_size(path, cache):
    key = f"{path}:{os.path.getsize(path)}:{os.path.getmtime(path)}"
    if key not in cache:
        n = 0
        with open(path, "rb") as f:
            comp = gzip.compress(f.read(), compresslevel=6)
            n = len(comp)
        cache[key] = n
    return cache[key]


def mib(b):
    return round(b / 2 ** 20, 1)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E = os.path.join(a.root, "export")
    cache_p = os.path.join(E, "gzip_sizes.json")
    cache = load(cache_p) or {}
    parity = load(os.path.join(E, "parity", "parity_report.json"))
    tstudy = load(os.path.join(E, "text", "text_quant_study.json"))
    texp = load(os.path.join(E, "text", "text_report.json"))
    vexp = load(os.path.join(E, "voice", "voice_export_report.json"))
    whisper = load(os.path.join(E, "whisper", "whisper_report.json"))
    bench = {}
    for f in glob.glob(os.path.join(E, "bench", "*_t[0-9].json")):
        d = json.load(open(f))
        runner, kind = os.path.basename(f).split("_")[:2]
        var = d["model"].split("_", 1)[1][:-5]
        bench[(runner, kind, var, d["threads"])] = d
    res = {"voice": {}, "text": {}, "fusion": parity["fusion"] if parity else [], "whisper": whisper, "bench": {}}
    for v in V_ORDER:
        p = os.path.join(E, "voice", f"voice_{v}.onnx")
        if not os.path.exists(p):
            continue
        pv = parity["voice"].get(v, {})
        res["voice"][v] = {"bytes": os.path.getsize(p), "gzip_bytes": gz_size(p, cache),
                           "vs_pytorch": pv.get("vs_pytorch"), "auroc": pv.get("auroc"), "auroc_delta": pv.get("auroc_delta"),
                           "export_check_by_length": (vexp or {}).get("checks", {}).get(v, {}).get("max_abs_by_length_s")}
    res["voice_pytorch_auroc"] = parity["voice"]["pytorch"]["auroc"]
    for v in T_ORDER:
        p = os.path.join(E, "text", f"text_{v}.onnx")
        if not os.path.exists(p):
            continue
        pt = parity["text"].get(v, {})
        res["text"][v] = {"bytes": os.path.getsize(p), "gzip_bytes": gz_size(p, cache),
                          "vs_pytorch_z": pt.get("vs_pytorch_z"), "max_abs_app_score": pt.get("max_abs_app_score"),
                          "ccc_vs_gold": pt.get("ccc_vs_gold")}
    res["text_pytorch_ccc"] = parity["text"]["fp32"]["ccc_vs_gold_pytorch"]
    res["text_sensitivity_scan"] = (tstudy or {}).get("sensitivity_q4_one_group_dev_mae_z")
    res["text_q8_blockwise"] = {k: v for k, v in (tstudy or {}).get("variants", {}).items() if k.startswith("q8")}
    for k, d in bench.items():
        res["bench"]["|".join(map(str, k))] = d
    json.dump(cache, open(cache_p, "w"))
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)

    L = ["# Browser export: measured results", "",
         "All numbers below were produced by the scripts in `browser_export/` on UCSB Pod (Intel Xeon Gold 6148, "
         "Slurm-allocated cores). *Native* = onnxruntime 1.22.0 (Python, CPU). *WASM* = onnxruntime-web 1.22.0 "
         "running its WebAssembly backend under Node 20 (same WASM kernels a browser uses; browser JIT, memory "
         "limits and thermal throttling are not reproduced). WebGPU was not measured (no browser GPU on Pod).", ""]
    L += ["## Voice model (WavLM-large + attentive pooling + regression head)", "",
          f"Held-out CREMA-D test speakers, {parity['voice']['pytorch']['n_clips']} clips, PyTorch reference AUROC "
          f"arousal {res['voice_pytorch_auroc']['arousal']:.3f} / valence {res['voice_pytorch_auroc']['valence']:.3f} / "
          f"dominance {res['voice_pytorch_auroc']['dominance']:.3f}.", "",
          "| variant | file MiB | gzip MiB | max abs err | MAE | min CCC vs PyTorch | AUROC A / V / D |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for v, r in res["voice"].items():
        o = r["vs_pytorch"]["overall"]; c = min(r["vs_pytorch"][d]["ccc"] for d in ("valence", "arousal", "dominance"))
        au = r["auroc"]
        L.append(f"| {v} | {mib(r['bytes'])} | {mib(r['gzip_bytes'])} | {o['max_abs']:.4f} | {o['mae']:.4f} | {c:.4f} | "
                 f"{au['arousal']:.3f} / {au['valence']:.3f} / {au['dominance']:.3f} |")
    L += ["", "Errors are in raw model units (0-1 scale, after the app's clip to [0, 1]).", "",
          "## Text model (RoBERTa-base + masked mean pooling + head)", "",
          f"EmoBank test split. PyTorch reference CCC vs gold V / A / D: "
          f"{res['text_pytorch_ccc']['valence']:.3f} / {res['text_pytorch_ccc']['arousal']:.3f} / {res['text_pytorch_ccc']['dominance']:.3f}.", "",
          "| variant | file MiB | gzip MiB | max abs err (z) | MAE (z) | max err in app score | CCC vs gold V / A / D |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for v, r in res["text"].items():
        o = r["vs_pytorch_z"]["overall"]; g = r["ccc_vs_gold"]
        L.append(f"| {v} | {mib(r['bytes'])} | {mib(r['gzip_bytes'])} | {o['max_abs']:.4f} | {o['mae']:.4f} | "
                 f"{r['max_abs_app_score']:.4f} | {g['valence']:.3f} / {g['arousal']:.3f} / {g['dominance']:.3f} |")
    L += ["", "App score = clip(0.5 + 0.18 z, 0, 1), so an error of 1 z is 0.18 on the app's 0-1 scale.", "",
          "## End to end: tone-versus-words contradiction on 6,340 held-out pairs", "",
          "Shipped `backend/fusion_config.json`, not refitted. Status agreement is against the PyTorch pipeline.", "",
          "| voice | text | AUROC | precision | recall | F1 | status agreement | max change in p_incongruent |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    keep_v = {"pytorch", "fp32", "fp16", "int8_dyn_pc", "q4", "q4g"}
    keep_t = {"pytorch", "fp32", "fp16", "w8", "int8_dyn_pc", "q4", "mixed"}
    for r in res["fusion"]:
        if r["voice"] in keep_v and r["text"] in keep_t and (r["voice"] == "pytorch" or r["text"] in ("pytorch", "w8", "fp16")):
            L.append(f"| {r['voice']} | {r['text']} | {r['contradiction_auroc']:.4f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"{r['f1']:.3f} | {r['status_agreement']:.4f} | {r['p_incongruent_max_abs_change']:.3f} |")
    if whisper:
        L += ["", "## Whisper (Transformers.js 3.8.1, onnx-community/whisper-base.en_timestamped @fa239a4)", "",
              f"{whisper['n_clips']} LibriSpeech clips ({whisper['audio_seconds'] / 60:.1f} min, CC BY 4.0). "
              "RTF is onnxruntime-node (native) with 4 threads, not browser speed.", "",
              "| system | WER vs reference text | WER vs faster-whisper (no prompt) | RTF | word timestamps (bad) |", "|---|---:|---:|---:|---:|"]
        for k, v in whisper.items():
            if not isinstance(v, dict) or "wer" not in v:
                continue
            vs = v.get("wer_vs_faster_whisper_no_prompt")
            ts = f"{v['word_timestamps']} ({v['bad_word_timestamps']})" if "word_timestamps" in v else "-"
            L.append(f"| {k} | {v['wer']:.4f} | {'-' if vs is None else f'{vs:.4f}'} | {v['rtf']:.3f} | {ts} |")
    L += ["", "## Speed and memory", "",
          "Voice: the app scores audio in windows of at most 10 s; `audio_Ns` = N/10 windows run one after another "
          "(warm session). `single_30s` = one 30 s pass. Times in seconds; RSS = peak resident memory of the process.", "",
          "| runner | variant | threads | init s | 10 s window | single 30 s | audio 60 s | audio 120 s | peak RSS MiB |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (runner, kind, var, th), d in sorted(bench.items(), key=lambda x: (x[0][1], x[0][0], V_ORDER.index(x[0][2]) if x[0][2] in V_ORDER else 9, x[0][3])):
        if kind != "voice":
            continue
        if d.get("error"):
            L.append(f"| {runner} | {var} | {th} | failed: {d['error'][:80]} | | | | | |"); continue
        it = d["items"] if isinstance(d["items"], dict) else {i["name"]: {"warm_ms_median": i["warm_ms"]} for i in d["items"]}
        sq = d.get("sequences", {})
        L.append(f"| {'WASM' if runner == 'web' else 'native'} | {var} | {th} | {d['init_ms'] / 1000:.1f} | "
                 f"{sq['audio_10s']['total_ms'] / 1000:.1f} | {it['single_30s.wav']['warm_ms_median'] / 1000:.1f} | "
                 f"{sq['audio_60s']['total_ms'] / 1000:.1f} | {sq['audio_120s']['total_ms'] / 1000:.1f} | {d['peak_rss_mb']:.0f} |")
    L += ["", "Text: warm latency per sentence (ms) at 16 / 64 / 128 tokens.", "",
          "| runner | variant | threads | init s | 16 tok | 64 tok | 128 tok | peak RSS MiB |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (runner, kind, var, th), d in sorted(bench.items(), key=lambda x: (x[0][0], T_ORDER.index(x[0][2]) if x[0][2] in T_ORDER else 9, x[0][3])):
        if kind != "text":
            continue
        if d.get("error"):
            L.append(f"| {runner} | {var} | {th} | failed: {d['error'][:80]} | | | | |"); continue
        if isinstance(d["items"], dict):
            ws = [v["warm_ms_median"] for v in d["items"].values()]
        else:
            ws = [i["warm_ms"] for i in d["items"]]
        L.append(f"| {'WASM' if runner == 'web' else 'native'} | {var} | {th} | {d['init_ms'] / 1000:.1f} | "
                 + " | ".join(f"{w:.0f}" for w in ws) + f" | {d['peak_rss_mb']:.0f} |")
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
