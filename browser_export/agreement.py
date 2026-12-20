"""
Browser vs server agreement on whole recordings.

Compares the browser app's results (headless Chromium, the shipped 4-bit voice + 8-bit text pack) with
the Python server's (full-precision PyTorch models) on the same recordings: 60 short talks, each six
CREMA-D clips from one held-out test speaker (make_talks.py). Utterances are paired by time overlap
(IoU >= 0.5).
  python agreement.py --server agreement/server_trace.json --browser agreement/browser_rows.json \
      [--browser-asr agreement/browser_asr.json] --out agreement/agreement_report.json
"same_transcript": the browser scores the server's transcript rows, so differences come from the
models and the JavaScript pipeline. "own_transcript": the browser also transcribes (Whisper base.en in
Transformers.js), so ASR differences add to them.
"""
import argparse
import json
import re

import numpy as np

STATUSES = ["congruent", "incongruent", "uncertain", "voice_adds", "single_channel"]


def iou(a, b):
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def pair(srv, brw):
    out, used = [], set()
    for s in srv:
        best, bi = 0.0, None
        for i, b in enumerate(brw):
            if i not in used and iou(s, b) > best:
                best, bi = iou(s, b), i
        if bi is not None and best >= 0.5:
            used.add(bi)
            out.append((s, brw[bi]))
    return out


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def wer(ref, hyp):
    norm = lambda t: re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()
    r, h = norm(ref), norm(hyp)
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return int(d[-1]), len(r)


def compare(server, browser):
    pairs, n_srv, n_brw, errs, words, failed = [], 0, 0, 0, 0, 0
    for talk, s in server.items():
        b = browser.get(talk)
        if b is None or b.get("error"):
            failed += 1
            continue
        n_srv += len(s["fused"]); n_brw += len(b["rows"])
        pairs += pair(s["fused"], b["rows"])
        e, n = wer(" ".join(r["text"] for r in s["fused"]), " ".join(r["text"] for r in b["rows"]))
        errs += e; words += n
    st_s = [s["status"] for s, _ in pairs]; st_b = [b["status"] for _, b in pairs]
    flag_s = np.array([x == "incongruent" for x in st_s]); flag_b = np.array([x == "incongruent" for x in st_b])
    both = [(s, b) for s, b in pairs if s["status"] == b["status"] == "incongruent"]
    type_agree = [((s.get("conflict") or {}).get("type")) == b["type"] for s, b in both]
    dp = np.array([abs(s["p_incongruent"] - b["p"]) for s, b in pairs if s["p_incongruent"] is not None and b["p"] is not None])
    dv = {k: float(np.mean([abs(s["voice_raw"][k] - b["voice_raw"][k]) for s, b in pairs if s.get("voice_raw") and b.get("voice_raw")]))
          for k in ("arousal", "dominance", "valence")}
    changes = {}
    for a, c in zip(st_s, st_b):
        if a != c:
            changes[f"{a}->{c}"] = changes.get(f"{a}->{c}", 0) + 1
    return {
        "talks": len(server), "talks_failed": failed, "server_utterances": n_srv, "browser_utterances": n_brw, "paired": len(pairs),
        "status_agreement": float(np.mean([a == c for a, c in zip(st_s, st_b)])),
        "status_kappa": kappa(st_s, st_b),
        "incongruent_flag_agreement": float(np.mean(flag_s == flag_b)),
        "server_flagged": int(flag_s.sum()), "browser_flagged": int(flag_b.sum()),
        "conflict_type_agreement": float(np.mean(type_agree)) if type_agree else None, "both_flagged": len(both),
        "p_incongruent_abs_diff": {"mean": float(dp.mean()), "p95": float(np.percentile(dp, 95)), "max": float(dp.max())},
        "voice_raw_mae": dv, "status_changes": changes,
        "transcript_wer_vs_server": errs / words if words else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--browser", required=True)
    ap.add_argument("--browser-asr")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    server = json.load(open(a.server))
    load = lambda p: {r["file"]: r for r in json.load(open(p))}
    rep = {"same_transcript": compare(server, load(a.browser))}
    if a.browser_asr:
        rep["own_transcript"] = compare(server, load(a.browser_asr))
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
