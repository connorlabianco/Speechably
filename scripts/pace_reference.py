"""
How fast do good talks go? Sets the limits for the "Fast stretch" chip (FAST and SLOW in frontend/src/studio/review.js).

  pip install pyarrow huggingface_hub pandas
  python scripts/pace_reference.py        # reads transcripts and timings of TED talks, not the audio

Source: TED-LIUM (CC BY-NC-ND 3.0), only totals are kept here. Pace is words divided by time, pauses included, over
stretches of at least 15 seconds with no gap over 3 seconds. Talks are halved by a hash to check that the limits hold.
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "pace.json")
FAST, SLOW, OLD, SECONDS, GAP = 225, 110, 180, 15, 3


def transcripts():
    fs = HfFileSystem()
    files = sorted(x for x in fs.ls("datasets/sanchit-gandhi/tedlium-data/data", detail=False) if x.endswith(".parquet"))

    def text_only(path):
        with fs.open(path, "rb", block_size=2**18) as f:
            return pq.ParquetFile(f).read(columns=["text", "file", "id"]).to_pandas()

    with ThreadPoolExecutor(8) as pool:
        d = pd.concat(pool.map(text_only, [f for f in files if "train" in f][::3] + [f for f in files if "train" not in f]))
    d = d[~d.text.str.contains("ignore_time")]
    d["talk"] = d.file.str.extract(r"/([^/]+)\.sph")
    d[["start", "end"]] = d.id.str.extract(r"-([\d.]+)-([\d.]+)-<").astype(float)
    # The transcripts split "it's" in two. <unk> marks a sound or a word that was not recognized, so the
    # true pace lies between counting it and not counting it.
    d["words"] = d.text.map(lambda t: sum(not w.startswith(("'", "<")) for w in t.split()))
    d["with_unknown"] = d.words + d.text.str.count("<unk>")
    return d[(d.end - d.start > 0.3) & (d.words > 0)].drop_duplicates(["talk", "start"]).sort_values(["talk", "start"])


def stretches(d, column):
    out = []
    for talk, g in d.groupby("talk"):
        s, e, n, i = g.start.to_numpy(), g.end.to_numpy(), g[column].to_numpy(), 0
        while i < len(g):
            j, words = i, n[i]
            while e[j] - s[i] < SECONDS and j + 1 < len(g) and s[j + 1] - e[j] < GAP:
                j += 1
                words += n[j]
            if e[j] - s[i] >= SECONDS:
                out.append((talk, 60 * words / (e[j] - s[i])))
            i = j + 1
    x = pd.DataFrame(out, columns=["talk", "wpm"])
    x["half"] = x.talk.map(lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16) % 2)
    return x


if __name__ == "__main__":
    d = transcripts()
    result = {"talks": int(d.talk.nunique()), "hours_of_speech": round(float((d.end - d.start).sum() / 3600), 1),
              "limits": {"fast": FAST, "slow": SLOW, "seconds": SECONDS}}
    for name, column in (("without_unknown_sounds", "words"), ("with_unknown_sounds", "with_unknown")):
        x = stretches(d, column)
        most = x.groupby("talk").wpm.max()
        result[name] = {
            "stretches": len(x), "percentiles_5_50_95": [int(v) for v in x.wpm.quantile([0.05, 0.5, 0.95]).round()],
            "share_over_fast_in_each_half": [round(float(x.wpm[x.half == h].gt(FAST).mean()), 3) for h in (0, 1)],
            "share_under_slow": round(float(x.wpm.lt(SLOW).mean()), 3),
            f"share_over_{OLD}": round(float(x.wpm.gt(OLD).mean()), 3),
            f"talks_with_a_stretch_over_{OLD}": round(float(most.gt(OLD).mean()), 3), "talks_with_a_fast_stretch": round(float(most.gt(FAST).mean()), 3)}
    json.dump(result, open(OUT, "w"), indent=1)
    print(json.dumps(result, indent=1))
