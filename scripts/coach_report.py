"""
Results of the coach A/B test (docs/COACH_TEST.md). Reads trials.json, coach_people.json and coach_replies.json,
saved from D1 with the commands in that file.

  python scripts/coach_report.py                    # counts and health checks only
  python scripts/coach_report.py --phase pilot      # overall spread for planning, both groups together
  python scripts/coach_report.py --final            # the result, once the planned number of people is in

The planned size and coach version are in reports/coach_test_plan.json. Set and commit them before the main phase.
The test uses exactly the first that many people, so running this again later gives the same answer.
"""
import argparse
import json
import os
import sys

import pandas as pd
from scipy import stats

from study_report import first, load, split_check

PLAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "coach_test_plan.json")


def per_person(r):
    """One row per person. Unrated replies count as 0 in the main measure, so rating less cannot help a version."""
    shown = r[r.ok.eq(1)]
    g = shown.groupby("trial")
    d = pd.DataFrame(dict(replies=g.size(), up=g.vote.apply(lambda v: v.eq("up").sum()), down=g.vote.apply(lambda v: v.eq("down").sum()),
                          wait=g.ms.median()))
    d["net"] = (d.up - d.down) / d.replies
    d["rated"] = (d.up + d.down) / d.replies
    d["up_if_rated"] = (d.up / (d.up + d.down)).where(d.up + d.down > 0)
    d["asked_again"] = (d.replies > 1).astype(float)
    return d


def compare(x, y):
    """Average person with notes minus average person without, Welch's t."""
    x, y = x.dropna().to_numpy(float), y.dropna().to_numpy(float)
    if min(len(x), len(y)) < 2:
        return None
    gap = float(x.mean() - y.mean())
    out = dict(people=[len(x), len(y)], notes=round(float(x.mean()), 3), plain=round(float(y.mean()), 3), gap=round(gap, 3))
    if x.std() + y.std() == 0:
        return out
    t = stats.ttest_ind(x, y, equal_var=False)
    ci = t.confidence_interval()
    return dict(out, ci=[round(float(ci.low), 3), round(float(ci.high), 3)], p=round(float(t.pvalue), 4))


def report(trials, people, replies, phase="main", final=False, plan=None):
    t = trials[trials.phase.eq(phase)]
    back = t.returning_visitor.astype(bool)
    p = people[people.trial.isin(t.id)]
    # Someone who opened the coach but asked nothing saw no difference between the groups.
    r = replies[replies.trial.isin(p.trial)] if len(replies) else pd.DataFrame(columns=["trial", "ok", "ms", "vote", "version", "cited"])
    p = p[p.trial.isin(r.trial)]
    n = p.arm.value_counts().reindex(["notes", "plain"], fill_value=0)
    out = {"phase": phase, "people_with_a_reply": int(len(p)), "groups": n.to_dict(), "split_p": round(split_check(*n), 4),
           "left_out_because_they_took_part_before": int(p.trial.isin(t.id[back]).sum()),
           "replies": int(r.ok.eq(1).sum()), "failed": int(r.ok.eq(0).sum()), "coach_versions": sorted(r.version.unique())}
    if out["split_p"] < 0.001:
        out["warning"] = "The two groups are too uneven to be chance. Fix the cause before using any result."
    p = p[~p.trial.isin(t.id[back])]
    r = r[r.trial.isin(p.trial)]
    d = per_person(r)
    out["ready"] = len(d)
    if phase == "pilot":     # both groups together, so the pilot cannot hint at a winner
        if len(d) > 1:
            out["together"] = dict(net_average=round(float(d.net.mean()), 3), net_sd=round(float(d.net.std()), 3),
                                   replies_per_person=round(float(d.replies.mean()), 2), share_rated=round(float(d.rated.mean()), 3))
        return out
    if phase != "aa" and not final:
        return out
    if phase == "main":
        if not (plan or {}).get("people") or not plan.get("coach_version"):
            raise SystemExit("Set the planned size and coach version in reports/coach_test_plan.json first. The result stays hidden until then.")
        if set(r.version) - {plan["coach_version"]}:
            raise SystemExit(f"Replies from other coach versions are mixed in: {sorted(r.version.unique())}. The result stays hidden.")
        out["planned"] = {k: plan[k] for k in ("people", "coach_version")}
        if len(d) < plan["people"]:
            out["result"] = f"hidden: {len(d)} of {plan['people']} people"
            return out
        if "warning" in out:
            out["result"] = "hidden: the split is broken"
            return out
        d = d[d.index.isin(first(t, d.index, plan["people"]))]
    # People whose every reply failed have no main measure, but their failures count, up to the last person included.
    until = t.created[t.id.isin(d.index)].max()
    r = r[r.trial.isin(t.id[t.created <= until])]
    arm = p.set_index("trial").arm
    side = lambda col: compare(d[col][arm[d.index].eq("notes")], d[col][arm[d.index].eq("plain")])  # noqa: E731
    out["result"] = {"net helpful rate": side("net")}
    out["also"] = {"thumbs up among rated replies": side("up_if_rated"), "share of replies rated": side("rated"), "asked again": side("asked_again")}
    failed = r.groupby(r.trial.map(arm)).ok.agg(lambda x: round(float(x.eq(0).mean()), 3)).to_dict()
    wait = d.groupby(arm[d.index]).wait.median().round().astype(int).to_dict()
    cited = r[r.ok.eq(1)].groupby(r.trial.map(arm)).cited.agg(lambda x: round(float(x.gt(0).mean()), 3)).to_dict()
    out["guardrails"] = {"failed replies": failed, "typical wait, ms": wait}
    out["check: replies that cited a study"] = cited      # must be 0 without notes
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--phase", default="main", choices=["aa", "pilot", "main"])
    ap.add_argument("--final", action="store_true")
    x = ap.parse_args()
    d = [load(f"{x.dir}/{k}.json") for k in ("trials", "coach_people", "coach_replies")]
    if not len(d[1]):
        sys.exit("Nobody has used the coach in the test yet.")
    print(json.dumps(report(*d, phase=x.phase, final=x.final, plan=json.load(open(PLAN))), indent=1))
