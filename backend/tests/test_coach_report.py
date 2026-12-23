"""The coach test finds a real effect, stays quiet without one, and hides the result until the planned size."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import coach_report as cr  # noqa: E402

PLAN = dict(people=200, coach_version="coach-1")
MAIN = "net helpful rate"


def world(n=300, up=(0.6, 0.6), seed=0, phase="main", rated=(0.6, 0.6)):
    r = np.random.default_rng(seed)
    T, P, R = [], [], []
    for i in range(n):
        k, side = f"t{i}", int(r.integers(2))
        T.append(dict(id=k, phase=phase, created=i, returning_visitor=0))
        P.append(dict(trial=k, arm=["notes", "plain"][side], created=i))
        happy = r.beta(up[side] * 6, (1 - up[side]) * 6)
        for j in range(1 + r.poisson(1.5)):
            vote = ("up" if r.random() < happy else "down") if r.random() < rated[side] else None
            R.append(dict(trial=k, reply=f"{k}-{j}", ok=1, ms=2000, cited=1 - side, version="coach-1", vote=vote))
    return pd.DataFrame(T), pd.DataFrame(P), pd.DataFrame(R)


def test_the_result_is_hidden_until_the_planned_size():
    w = world(150)
    assert "result" not in cr.report(*w)
    with pytest.raises(SystemExit):
        cr.report(*w, final=True, plan=dict(PLAN, people=None))
    assert cr.report(*w, final=True, plan=PLAN)["result"] == "hidden: 150 of 200 people"


def test_the_pilot_never_shows_the_groups_apart():
    r = cr.report(*world(60, up=(0.9, 0.3), phase="pilot"), phase="pilot", final=True)
    assert "result" not in r and set(r["together"]) == {"net_average", "net_sd", "replies_per_person", "share_rated"}


def test_more_people_later_do_not_change_the_result():
    t, p, r = world(500, up=(0.8, 0.5))
    early = t.id[t.created < 260]
    r = pd.concat([r[~r.trial.isin(["t5", "t480"])], r[r.trial.isin(["t5", "t480"])].assign(ok=0, vote=None)])
    a = cr.report(t[t.id.isin(early)], p[p.trial.isin(early)], r[r.trial.isin(early)], final=True, plan=PLAN)
    b = cr.report(t, p, r, final=True, plan=PLAN)
    assert a["result"] == b["result"] and a["guardrails"] == b["guardrails"]


def test_a_real_effect_is_found_and_false_alarms_stay_near_5_percent():
    x = cr.report(*world(600, up=(0.85, 0.5)), final=True, plan=dict(PLAN, people=500))
    assert x["result"][MAIN]["ci"][0] > 0
    assert x["check: replies that cited a study"] == {"notes": 1.0, "plain": 0.0}
    p = [cr.report(*world(200, seed=s), final=True, plan=PLAN)["result"][MAIN]["p"] < 0.05 for s in range(120)]
    assert np.mean(p) < 0.12


def test_getting_fewer_ratings_is_not_a_win():
    t, p, r = world(4000, up=(0.6, 0.6), rated=(0.2, 0.8), seed=3)
    x = cr.report(t, p, r, final=True, plan=dict(PLAN, people=4000))
    assert x["result"][MAIN]["gap"] < 0
    assert x["also"]["share of replies rated"]["gap"] < -0.5


def test_mixed_versions_broken_splits_and_returning_people():
    t, p, r = world(300)
    r2 = r.copy()
    r2.loc[4, "version"] = "coach-2"
    with pytest.raises(SystemExit, match="mixed"):
        cr.report(t, p, r2, final=True, plan=PLAN)
    p2 = p.assign(arm=["notes"] * 220 + ["plain"] * 80)
    assert cr.report(t, p2, r, final=True, plan=PLAN)["result"] == "hidden: the split is broken"
    t.loc[:99, "returning_visitor"] = 1
    x = cr.report(t, p, r)
    assert x["left_out_because_they_took_part_before"] == 100 and x["ready"] == 200


def test_failed_replies_count_as_failures_not_as_replies():
    t, p, r = world(250)
    bad = r[r.trial.isin(["t1", "t2"])].assign(ok=0, vote=None)
    x = cr.report(t, p, pd.concat([r[~r.trial.isin(["t1", "t2"])], bad]), final=True, plan=PLAN)
    assert x["failed"] == len(bad) and x["ready"] == 248
    assert sum(x["guardrails"]["failed replies"].values()) > 0


def test_people_who_only_opened_the_coach_are_not_counted():
    t, p, _ = world(5)
    x = cr.report(t, p, pd.DataFrame())
    assert x["people_with_a_reply"] == 0 and x["ready"] == 0
