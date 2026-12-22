"""
Results of the listening study (docs/STUDY.md). Reads the study tables, saved from D1:

  cd frontend
  for t in trials answers events talks; do
    npx wrangler@4 d1 execute speechably --remote --env production --json --command "SELECT * FROM $t" > ../$t.json
  done
  cd .. && python scripts/study_report.py              # counts and health checks only
  python scripts/study_report.py --phase pilot         # the pilot's shares, used to plan the main study
  python scripts/study_report.py --final               # results, for each question that has reached its planned size

The planned sizes are in reports/study_plan.json. Set and commit them before the main phase starts. Each
question uses exactly its first N people, so running this again later, or with more people, gives the same answer.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PLAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "study_plan.json")
WINDOW_DAYS = 7      # an analysis counts for the page test if it finishes within a week of the first visit
FEWEST = 20          # fewer people than this give intervals that are too narrow
DAY = 86_400_000


def load(path):
    d = json.load(open(path))
    if isinstance(d, list) and d and isinstance(d[0], dict) and "results" in d[0]:   # wrangler's wrapper
        d = d[0]["results"]
    return pd.DataFrame(d)


def shares(d):
    """Share of each answer by kind of line, and how many answers there are."""
    if not len(d):
        return {}
    s = pd.crosstab(d.kind, d.answer, normalize="index").reindex(columns=["off", "fits", "unsure"], fill_value=0).round(3)
    return {k: dict(r, n=int((d.kind == k).sum())) for k, r in s.to_dict("index").items()}


def clip_gap(d, a="pick", b="random"):
    """Difference between the average clip of each kind (Welch's t on clip means). Clips differ in how odd they
    sound whoever listens, so the clips are the sample here, not only the people."""
    m = d.answer.eq("off").astype(float).groupby([d.kind, d["item"]]).mean()
    kinds = m.index.get_level_values(0)
    if min((kinds == a).sum(), (kinds == b).sum()) < 10:
        return None
    x, y = m[a].to_numpy(), m[b].to_numpy()
    if x.std() + y.std() == 0:
        return None
    t = stats.ttest_ind(x, y, equal_var=False)
    ci = t.confidence_interval()
    return dict(clips=[len(x), len(y)], picks=round(float(x.mean()), 3), random=round(float(y.mean()), 3),
                gap=round(float(x.mean() - y.mean()), 3), ci=[round(float(ci.low), 3), round(float(ci.high), 3)], p=round(float(t.pvalue), 4))


def person_gap(d, a, b):
    """Average over people of (share off for kind a) - (share off for kind b), for people who rated both."""
    off = d.answer.eq("off").astype(float).groupby([d.trial, d.kind]).mean().unstack()
    p = off.reindex(columns=[a, b]).dropna()
    if len(p) < FEWEST:
        return f"needs {FEWEST} people who rated both kinds, has {len(p)}"
    g = (p[a] - p[b]).to_numpy()
    half = stats.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / math.sqrt(len(g))
    return dict(people=len(p), first=round(float(p[a].mean()), 3), second=round(float(p[b].mean()), 3), gap=round(float(g.mean()), 3),
                ci=[round(float(g.mean() - half), 3), round(float(g.mean() + half), 3)])


def first(t, ids, n):
    """The first n of these people, by when they arrived."""
    return set(t[t.id.isin(ids)].sort_values(["created", "id"]).id.head(n))


def both(d, a, b):
    k = d.groupby("trial").kind.agg(set)
    return set(k.index[k.map(lambda s: {a, b} <= s)]) if len(k) else set()


def split_check(n1, n2):
    """P value for a 50/50 split. A tiny value means the randomiser or the logging is broken."""
    n = n1 + n2
    return 1.0 if not n else math.erfc(abs(n1 - n2) / math.sqrt(n) / math.sqrt(2))


def two_shares(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se0 = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    # Newcombe's interval holds up for small groups and shares near 0 or 1.
    def wilson(p, n, z=1.96):
        c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)
    (l1, u1), (l2, u2) = wilson(p1, n1), wilson(p2, n2)
    d = p1 - p2
    return dict(tutorial=[k1, n1, round(p1, 3)], sample=[k2, n2, round(p2, 3)], gap=round(d, 3),
                ci=[round(d - math.hypot(p1 - l1, u2 - p2), 3), round(d + math.hypot(u1 - p1, p2 - l2), 3)],
                p=round(math.erfc(abs(d) / se0 / math.sqrt(2)), 4) if se0 else 1.0)


def report(trials, answers, events, phase="main", final=False, plan=None, talks=None):
    t = trials[trials.phase.eq(phase)]
    back = t.returning_visitor.astype(bool)
    a = answers[answers.trial.isin(t.id)] if len(answers) else pd.DataFrame(columns=["trial", "item", "source", "kind", "score", "answer", "version"])
    e = events[events.trial.isin(t.id)] if len(events) else pd.DataFrame(columns=["trial", "name", "created"])
    n = t.arm.value_counts().reindex(["tutorial", "sample"], fill_value=0)
    out = {"phase": phase, "visitors": int(len(t)), "groups": n.to_dict(), "split_p": round(split_check(*n), 4),
           "left_out_because_they_took_part_before": int(back.sum()), "model_versions": sorted(a.version.unique()),
           "events": {k: int(v) for k, v in e.name.value_counts().items()},
           "answers": {f"{s} {k}": int(v) for (s, k), v in a.groupby(["source", "kind"]).size().items()}}
    if talks is not None and len(talks):
        c = pd.DataFrame([json.loads(x) for x in talks[talks.trial.isin(t.id)].counts])
        if len(c):      # how often each version flags, over whole recordings; says nothing about who is right
            out["recordings"] = dict(n=len(c), without_new_flags=int((c.new_flags == 0).sum()), lines=int(c.lines.sum()),
                                     share_flagged_now=round(float(c.new_flags.sum() / c.lines.sum()), 3),
                                     share_flagged_version_2=round(float(c.old_flags.sum() / c.lines.sum()), 3))
    if "signals" in a and a.source.eq("own").any():
        out["own_lines_with_model_numbers"] = round(float(a[a.source.eq("own")].signals.notna().mean()), 3)
    if out["split_p"] < 0.001:
        out["warning"] = "The two groups are too uneven to be chance. Fix the cause before using any result."
    t = t[~back]
    a = a[a.trial.isin(t.id)]
    tut, own = a[a.source.eq("tutorial")], a[a.source.eq("own")]
    # Everyone who arrived at least a week before the newest record has had the full window to finish an analysis.
    now = max(float(x.created.max()) for x in (trials, answers, events) if len(x))
    ripe = t[t.created <= now - WINDOW_DAYS * DAY]
    ready = {"listeners": both(tut, "pick", "random"), "own_talk": both(own, "new", "random"), "visitors": set(ripe.id)}
    out["ready"] = {k: len(v) for k, v in ready.items()}
    if phase != "main":      # the pilot plans the study and the A/A phase tests the setup, so neither is a result
        out["shares"] = {"tutorial": shares(tut), "own": shares(own)}
        out["page"] = page(ripe, e)
        return out
    if not final:
        return out
    plan = plan or {}
    if any(not plan.get(k) for k in [*ready, "model_version"]):
        raise SystemExit("Set the planned sizes and model version in reports/study_plan.json first. Results stay hidden until then.")
    out["planned"] = {k: plan[k] for k in [*ready, "model_version"]}
    if set(a.version) - {plan["model_version"]}:
        raise SystemExit(f"Answers from other model versions are mixed in: {sorted(a.version.unique())}. Results stay hidden.")
    r = out["results"] = {}

    def when_ready(key, title, make):
        have, want = len(ready[key]), plan[key]
        r[title] = make(first(t, ready[key], want)) if have >= want else f"hidden: {have} of {want} people"

    def listeners(ids):
        d = tut[tut.trial.isin(ids)]
        k = d[d.kind.eq("known")]
        ok = k.answer.eq(np.where(k.score > 0, "off", "fits")).groupby(k.trial).agg(["sum", "size"])   # above 0 the two disagree
        careless = set(ok.index[(ok["size"] == 2) & (ok["sum"] == 0)])
        day = d[~d.kind.eq("known")]
        return {"result": clip_gap(day), "without people who missed both known clips": clip_gap(day[~day.trial.isin(careless)]) if careless else "nobody",
                "for these exact clips only, by person": person_gap(day, "pick", "random"), "shares": shares(day)}

    def talk(ids):
        d = own[own.trial.isin(ids)]
        return {"result": person_gap(d, "new", "random"), "shares": shares(d),
                "new flags against lines only the previous version flagged": person_gap(d, "new", "old")}

    when_ready("listeners", "1. everyday clips: model picks against random lines", listeners)
    when_ready("own_talk", "2. own talk: new flags against random lines", talk)
    when_ready("visitors", "3. page test: share who analyzed a recording within a week", lambda ids: page(ripe[ripe.id.isin(ids)], e))
    return out


def page(t, e):
    n = t.arm.value_counts().reindex(["tutorial", "sample"], fill_value=0)
    if n.min() < 5:
        return None
    d = e[e.name.eq("analysis_done")].merge(t[["id", "created"]], left_on="trial", right_on="id", suffixes=("", "_visit"))
    done = t.id.isin(d.trial[d.created - d.created_visit <= WINDOW_DAYS * DAY])
    g = done.groupby(t.arm).agg(["sum", "size"]).astype(int)
    return two_shares(*g.loc["tutorial"], *g.loc["sample"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--phase", default="main", choices=["aa", "pilot", "main"])
    ap.add_argument("--final", action="store_true")
    x = ap.parse_args()
    d = [load(f"{x.dir}/{k}.json") for k in ("trials", "answers", "events", "talks")]
    if not len(d[0]):
        sys.exit("No visits recorded yet.")
    print(json.dumps(report(*d[:3], talks=d[3], phase=x.phase, final=x.final, plan=json.load(open(PLAN))), indent=1))
