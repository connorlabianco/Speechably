"""The study report finds a real effect, stays quiet without one, and hides results until each question is ready."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import study_report as sr  # noqa: E402

CLIPS = 28
FIRST, SECOND, THIRD = "1. everyday clips: model picks against random lines", "2. own talk: new flags against random lines", \
    "3. page test: share who analyzed a recording within a week"
PLAN = dict(model_version="tone-1", listeners=100, own_talk=40, visitors=250)


def world(n=300, off=(0.5, 0.2, 0.3), page=(0.4, 0.2), seed=0, phase="main", clip_sd=0.0):
    """off: chance of 'off' for model picks, random lines and lines only the earlier version flagged.
    clip_sd: how much clips of one kind differ from each other (logit scale)."""
    r = np.random.default_rng(seed)
    odds = lambda p: np.log(p / (1 - p))  # noqa: E731
    chance = {k: 1 / (1 + np.exp(-(odds(p) + r.normal(0, clip_sd, CLIPS)))) for k, p in zip("pr", off)}
    say = lambda p: "off" if r.random() < p else r.choice(["fits", "unsure"], p=[0.8, 0.2])  # noqa: E731
    turn = {"p": [], "r": []}
    T, A, E = [], [], []
    for i in range(n):
        k, arm, at = f"t{i}", r.choice(["tutorial", "sample"]), i * 3_600_000
        T.append(dict(id=k, arm=arm, phase=phase, created=at, returning_visitor=0))
        base = dict(trial=k, version="tone-1", created=at)
        if arm == "tutorial":
            A += [dict(base, item="k1", source="tutorial", kind="known", score=0.9, answer=say(0.8)),
                  dict(base, item="k2", source="tutorial", kind="known", score=-0.9, answer="fits")]
            for kind, name in (("p", "pick"), ("r", "random")):
                turn[kind] = turn[kind] or list(r.permutation(CLIPS))       # even ratings, like the server's queue
                c = turn[kind].pop()
                A.append(dict(base, item=f"{kind}{c}", source="tutorial", kind=name, score=0.5, answer=say(chance[kind][c])))
        if r.random() < page[arm != "tutorial"]:
            E.append(dict(trial=k, name="analysis_done", created=at + 60_000))
            A += [dict(base, item="n1", source="own", kind="new", score=0.6, answer=say(off[0])),
                  dict(base, item="n2", source="own", kind="new", score=0.5, answer=say(off[0])),
                  dict(base, item="o", source="own", kind="old", score=0.1, answer=say(off[2])),
                  dict(base, item="r", source="own", kind="random", score=-0.5, answer=say(off[1]))]
    T.append(dict(id="late", arm="sample", phase="other", created=n * 3_600_000 + 8 * sr.DAY, returning_visitor=0))
    return pd.DataFrame(T), pd.DataFrame(A), pd.DataFrame(E)


def test_each_question_stays_hidden_until_its_own_people_are_in():
    w = world(300)
    counts = sr.report(*w)
    assert "results" not in counts and counts["visitors"] == 300 and counts["ready"]["listeners"] < 200
    with pytest.raises(SystemExit):
        sr.report(*w, final=True)
    with pytest.raises(SystemExit):
        sr.report(*w, final=True, plan=dict(PLAN, visitors=None))
    r = sr.report(*w, final=True, plan=dict(PLAN, listeners=200))["results"]    # 300 visitors, but fewer than 200 listeners
    assert r[FIRST].startswith("hidden") and isinstance(r[SECOND], dict) and isinstance(r[THIRD], dict)


def test_looking_again_with_more_people_gives_the_same_answer():
    t, a, e = world(600)
    part = t[t.created <= t.created.iloc[400]].id
    early = [t[t.id.isin(part) | t.id.eq("late")], a[a.trial.isin(part)], e[e.trial.isin(part)]]
    assert sr.report(*early, final=True, plan=PLAN)["results"] == sr.report(t, a, e, final=True, plan=PLAN)["results"]


def test_real_differences_are_found():
    r = sr.report(*world(900), final=True, plan=dict(PLAN, listeners=300, own_talk=150, visitors=800))["results"]
    for x in (r[FIRST]["result"], r[SECOND]["result"]):
        assert x["ci"][0] > 0 and abs(x["gap"] - 0.3) < 0.12
    against = r[SECOND]["new flags against lines only the previous version flagged"]
    assert abs(against["gap"] - 0.2) < 0.15
    assert r[THIRD]["p"] < 0.01 and r[THIRD]["ci"][0] > 0


def test_false_alarms_stay_near_5_percent_even_when_clips_differ_a_lot():
    hits, plan = np.zeros(3), dict(PLAN, listeners=190, own_talk=90, visitors=400)
    for s in range(150):
        r = sr.report(*world(420, off=(0.3, 0.3, 0.3), page=(0.3, 0.3), seed=s, clip_sd=1.2), final=True, plan=plan)["results"]
        ci = [r[q]["result"]["ci"] if isinstance(r[q], dict) else [-1, 1] for q in (FIRST, SECOND)]
        hits += [ci[0][0] > 0 or ci[0][1] < 0, ci[1][0] > 0 or ci[1][1] < 0, r[THIRD]["p"] < 0.05]
    assert (hits / 150 < 0.11).all(), hits / 150


def test_people_who_took_part_before_and_late_analyses_do_not_count():
    t, a, e = world(300)
    t.loc[:99, "returning_visitor"] = 1
    r = sr.report(t, a, e)
    assert r["left_out_because_they_took_part_before"] == 100 and r["ready"]["visitors"] == 200
    e["created"] += 30 * sr.DAY
    late = sr.report(t, a, e, final=True, plan=dict(PLAN, listeners=50, own_talk=30, visitors=150))["results"][THIRD]
    assert late["tutorial"][0] == late["sample"][0] == 0


def test_two_model_versions_are_never_mixed():
    t, a, e = world(300)
    a.loc[5, "version"] = "tone-2"
    with pytest.raises(SystemExit, match="mixed"):
        sr.report(t, a, e, final=True, plan=PLAN)


def test_the_pilot_shows_shares_for_planning():
    r = sr.report(*world(80, phase="pilot"), phase="pilot")
    assert "results" not in r and r["shares"]["tutorial"]["pick"]["n"] > 20 and "unsure" in r["shares"]["own"]["new"]


def test_broken_split_is_reported():
    t, a, e = world(200)
    t.loc[:199, "arm"] = ["tutorial"] * 140 + ["sample"] * 60
    assert "warning" in sr.report(t, a, e)
    assert sr.split_check(100, 100) == 1


def test_an_empty_study_does_not_crash():
    t, _, _ = world(20)
    r = sr.report(t, pd.DataFrame(), pd.DataFrame(), final=True, plan=PLAN)
    assert all(v.startswith("hidden") for v in r["results"].values())


def test_wrangler_output_is_read(tmp_path):
    f = tmp_path / "x.json"
    f.write_text('[{"results": [{"id": "a", "arm": "sample"}], "success": true}]')
    assert sr.load(f).arm.tolist() == ["sample"]


def test_whole_recordings_are_counted_also_without_flags():
    t, a, e = world(60)
    talks = pd.DataFrame([dict(trial="t0", counts='{"lines": 20, "new_flags": 0, "old_flags": 8}'),
                          dict(trial="t1", counts='{"lines": 20, "new_flags": 2, "old_flags": 12}')])
    r = sr.report(t, a, e, talks=talks)["recordings"]
    assert r == dict(n=2, without_new_flags=1, lines=40, share_flagged_now=0.05, share_flagged_version_2=0.5)
