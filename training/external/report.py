"""
Reads the scores written by score.py and prints the two external tests described in docs/BENCHMARKS.md, section 1.

  python report.py --vab <benchmark folder> --sims <label table> --scores <folder> --out reports/external.json
"""
import argparse
import csv
import json

import numpy as np
import pandas as pd

from measures import auroc, balanced_accuracy, equal_cells, explained_beyond, interval

DRAWS = 10000
GROUP = {"angry": "negative", "disgusted": "negative", "fearful": "negative", "sad": "negative", "happy": "positive", "neutral": "neutral"}
THREE = ["negative", "neutral", "positive"]


def r3(x):
    return [round(q, 3) for q in x] if isinstance(x, (list, tuple)) else round(float(x), 3)


def acted(a, rng):
    m = pd.DataFrame(json.loads(q) for q in open(a.vab + "/data/metadata.jsonl")).set_index("audio_id")
    m["truth"] = m.required_emotion.map(GROUP)
    m = m[m.truth.notna()]
    v = pd.read_csv(a.scores + "/vab_voice.csv", index_col=0).loc[m.index]
    w = pd.read_csv(a.scores + "/vab_words.csv", index_col=0).loc[m.index]
    s = pd.read_csv(a.scores + "/vab_server.csv", index_col=0).loc[m.index]
    win = json.load(open(a.scores + "/vab_windows.json"))
    top = lambda d: np.array(THREE)[d.to_numpy().argmax(1)]
    ans = {"speechably": top(v[["unhappy", "neutral", "happy"]]), "words alone": top(w)}
    p = pd.read_csv(a.vab + "/data/predictions.csv")
    p = p[p.audio_id.isin(m.index)]
    for name, q in p.groupby("model_name"):
        ans[name] = q.set_index("audio_id").mapped_label.map(GROUP).reindex(m.index).fillna("other").to_numpy()
    y = m.truth.to_numpy()
    idx = {g: np.where(y == g)[0] for g in THREE}
    boot = [np.concatenate([rng.choice(i, len(i)) for i in idx.values()]) for _ in range(DRAWS)]
    hit = {k: (q == y).astype(float) for k, q in ans.items()}
    # recall per group from the same resampled clips, for paired differences
    size = [len(idx[g]) for g in THREE]
    cut = np.cumsum([0, *size])
    ba = {k: np.mean([h[np.array(boot)[:, cut[i]:cut[i + 1]]].mean(1) for i in range(3)], 0) for k, h in hit.items()}
    out = {"clips": len(m), "groups": {g: len(i) for g, i in idx.items()}, "no_speech_found": int(sum(not win[k]["speech"] for k in m.index)), "systems": {}}
    for k in ans:
        out["systems"][k] = {"balanced_accuracy": r3(balanced_accuracy(y, ans[k], THREE)), "ci95": r3(interval(ba[k])), "accuracy": r3(hit[k].mean()),
                             "recall": {g: r3(hit[k][idx[g]].mean()) for g in THREE},
                             "speechably_minus_this": None if k == "speechably" else [r3(balanced_accuracy(y, ans["speechably"], THREE) - balanced_accuracy(y, ans[k], THREE)), *r3(interval(ba["speechably"] - ba[k]))]}
    rivals = [v for k, v in out["systems"].items() if k not in ("speechably", "words alone")]
    ours = out["systems"]["speechably"]
    out["place"] = {"rank": 1 + sum(v["balanced_accuracy"] > ours["balanced_accuracy"] for v in rivals), "of": len(rivals) + 1,
                    "clearly_better": sum(v["speechably_minus_this"][2] < 0 for v in rivals), "no_clear_difference": sum(v["speechably_minus_this"][1] <= 0 <= v["speechably_minus_this"][2] for v in rivals), "clearly_worse": sum(v["speechably_minus_this"][1] > 0 for v in rivals)}
    e = m.required_emotion.to_numpy()
    out["recall_by_emotion"] = {k: r3(hit["speechably"][e == k].mean()) for k in GROUP}
    pn = np.concatenate([idx["negative"], idx["positive"]])
    t = y[pn] == "positive"
    lean = {"current version": v.happy - v.unhappy, "previous fast version": v.vad2, "server model": s.valence, "words alone": w.words_happy - w.words_unhappy,
            "loudness": pd.Series({k: win[k]["loudness_db"] for k in m.index}), "length": m.duration_seconds}
    n = [rng.integers(0, len(idx["negative"]), len(idx["negative"])) for _ in range(DRAWS // 5)]
    q = [rng.integers(0, len(idx["positive"]), len(idx["positive"])) + len(idx["negative"]) for _ in range(DRAWS // 5)]
    out["happy_above_unhappy_auroc"] = {k: {"auroc": r3(auroc(x.to_numpy()[pn], t)), "ci95": r3(interval([auroc(x.to_numpy()[pn][j], t[j]) for j in map(np.concatenate, zip(n, q))]))} for k, x in lean.items()}
    return out


def rated(a, rng):
    d = pd.read_csv(a.sims, dtype={"video_id": str, "clip_id": str}, encoding="utf-8-sig")
    d.index = d.video_id + "__" + d.clip_id
    v = pd.read_csv(a.scores + "/sims_voice.csv", index_col=0).reindex(d.index)
    s = pd.read_csv(a.scores + "/sims_server.csv", index_col=0).reindex(d.index)
    win = json.load(open(a.scores + "/sims_windows.json"))
    ok = v.notna().all(axis=1) & s.notna().all(axis=1)
    T, A = np.sign(d.label_T).astype(int), np.sign(d.label_A).astype(int)
    lean = {"current version": v.happy - v.unhappy, "previous fast version": v.vad2, "server model": s.valence,
            "loudness": pd.Series({k: win[k]["loudness_db"] for k in d.index if k in win}).reindex(d.index),
            "length": pd.Series({k: win[k]["seconds"] for k in d.index if k in win}).reindex(d.index)}
    keep = (ok & T.ne(0) & A.ne(0)).to_numpy()
    t, y = T.to_numpy()[keep], (T.to_numpy() * A.to_numpy())[keep] < 0
    av = A.to_numpy()[keep]
    vid, g = np.unique(d.video_id.to_numpy()[keep], return_inverse=True)
    rows = [np.where(g == i)[0] for i in range(len(vid))]

    def main(i):
        """The planned main measure: happy minus unhappy against the word rating, the four combinations counted equally."""
        return auroc(-t[i] * X["current version"][i], y[i], equal_cells(t[i], av[i]))

    def score(x, i):
        """For comparing models whose scales have no common zero: opposite voice ranked beyond same voice, inside positive
        and inside negative words, averaged."""
        return np.mean([auroc(-k * x[i][t[i] == k], y[i][t[i] == k]) for k in (1, -1)])
    n = np.arange(keep.sum())
    X = {k: x.to_numpy(float)[keep] for k, x in lean.items()}
    B = DRAWS // 5
    bt, bm = {k: [] for k in X}, []
    for _ in range(B):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        bm.append(main(i))
        for k in X:
            bt[k].append(score(X[k], i))
    out = {"clips_labelled": len(d), "clips_scored": int(ok.sum()), "no_speech_found": int(sum(not win[k]["speech"] for k in d.index if k in win)), "videos": int(d.video_id.nunique()),
           "opposite_signs": int(y.sum()), "same_sign": int((~y).sum()), "videos_in_main_measure": len(vid), "clips_in_main_measure": int(len(y)),
           "main_auroc": {"auroc": r3(main(n)), "ci95": r3(interval(bm))}, "compared_inside_word_tone": {}}
    for k in X:
        out["compared_inside_word_tone"][k] = {"auroc": r3(score(X[k], n)), "ci95": r3(interval(bt[k])),
                                          "positive_words": r3(auroc(-X[k][t == 1], y[t == 1])), "negative_words": r3(auroc(X[k][t == -1], y[t == -1]))}
        if k != "current version":
            out["compared_inside_word_tone"][k]["current_minus_this"] = [r3(score(X["current version"], n) - score(X[k], n)), *r3(interval(np.array(bt["current version"]) - np.array(bt[k])))]
    part = d["mode"].to_numpy()[keep]
    out["by_part"] = {p: r3(main(np.where(part == p)[0])) for p in ("train", "valid", "test")}
    j = ok.to_numpy()
    yv, tv, gv = d.label_A.to_numpy(float)[j], d.label_T.to_numpy(float)[j], d.video_id.to_numpy()[j]
    base = np.c_[tv, tv == 0, tv > 0]
    out["voice_rating_explained_beyond_words"] = {}
    for k, extra in (("current version", v[["happy", "unhappy"]].to_numpy()[j]), ("previous fast version", v[["vad2"]].to_numpy()[j]), ("server model", s[["valence"]].to_numpy()[j])):
        saved, total, r2 = explained_beyond(base, extra, yv, gv)
        z = [(lambda q: saved[q].sum() / total[q].sum())(rng.integers(0, len(saved), len(saved))) for _ in range(DRAWS)]
        out["voice_rating_explained_beyond_words"][k] = {"added": r3(saved.sum() / total.sum()), "ci95": r3(interval(z)), "words_alone": r3(r2)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("vab", "sims", "scores", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"model": "tone-1, 4-bit, as shipped", "date": "2026-12-26", "acted_voices": acted(a, rng), "rated_voices": rated(a, rng)}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
