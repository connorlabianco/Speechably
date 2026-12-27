"""Clip labels: made by people only, and split opinions are never forced to a label."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import study_labels as sl  # noqa: E402

SPLIT = {"a": "train", "b": "train", "c": "test", "d": "train", "e": "train"}
SCORE = dict(a=0.5, b=-0.1, c=0.95, d=0.5, e=0.95)
OFF = dict(a=4, b=1, c=5, d=3, e=2)      # of 5 listeners each; e has only 2 answers


def world(phase="pilot", missed=()):
    T, A = [], []
    for i in range(25):
        T.append(dict(id=f"t{i}", phase=phase, returning_visitor=0, created=i))
        clip, turn = "abcde"[i // 5], i % 5
        base = dict(trial=f"t{i}", source="tutorial", version="tone-1")
        wrong = i in missed
        A += [dict(base, item="k1", kind="known", score=0.9, answer="fits" if wrong else "off"),
              dict(base, item="k2", kind="known", score=-0.9, answer="off" if wrong else "fits")]
        if clip != "e" or turn < 2:
            A.append(dict(base, item=clip, kind="pick" if SCORE[clip] > 0.234 else "random", score=SCORE[clip], answer="off" if turn < OFF[clip] else "fits"))
    return pd.DataFrame(T), pd.DataFrame(A)


def test_labels_follow_clear_majorities_only():
    d, _ = sl.build(*world(), SPLIT, "pilot")
    assert dict(zip(d["clip"], d.label)) == {"a": "off", "b": "fits", "c": "off", "d": "people disagree", "e": "too few answers"}


def test_the_people_record_says_nothing_about_the_model():
    d, _ = sl.build(*world(), SPLIT, "pilot")
    assert list(d.columns) == ["clip", "split", "off", "fits", "unsure", "share_off", "label"]
    t, a = world()
    a["score"], a["kind"] = a.score.where(a.kind.eq("known"), 0.0), a.kind.where(a.kind.eq("known"), "random")
    pd.testing.assert_frame_equal(d, sl.build(t, a, SPLIT, "pilot")[0])


def test_people_who_missed_both_known_clips_and_returning_people_are_left_out():
    d, info = sl.build(*world(missed=[0]), SPLIT, "pilot")
    assert info["left_out_missed_both_known"] == 1 and d.set_index("clip").off["a"] == 3
    t, a = world()
    t.loc[0, "returning_visitor"] = 1
    assert sl.build(t, a, SPLIT, "pilot")[0].set_index("clip").off["a"] == 3


def test_labels_stay_hidden_until_the_study_is_complete_and_every_clip_is_assigned():
    with pytest.raises(SystemExit, match="hidden"):
        sl.build(*world("main"), SPLIT, "main", dict(listeners=80))
    with pytest.raises(SystemExit, match="hidden"):
        sl.build(*world("main"), SPLIT, "main", dict(listeners=None))
    with pytest.raises(SystemExit, match="clip_split"):
        sl.build(*world(), {"a": "train"}, "pilot")


def test_the_shipped_split_is_balanced():
    s = json.load(open(os.path.join(ROOT, "reports", "clip_split.json")))
    assert sorted(s.values()).count("test") == 28 and len(s) == 56
