import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from feedback_report import report  # noqa: E402


def rows(label, trial, votes, heard=None):
    return [{"trial": trial, "label": label, "vote": v, "heard": heard, "played": 1} for v in votes]


def test_each_person_counts_once():
    d = rows("match", "busy", ["disagree"] * 40)
    for i in range(4):
        d += rows("match", f"p{i}", ["agree"])
    r = report(pd.DataFrame(d))["match"]
    assert (r["reactions"], r["people"]) == (44, 5)
    assert r["disagree, average person"] == 0.2


def test_few_people_and_unsure_lines():
    d = rows("strong", "a", ["disagree"], "fits")
    for i in range(5):
        d += rows("unsure", f"p{i}", [None], "off" if i else "fits")
    r = report(pd.DataFrame(d))
    assert "hidden" in r["strong"]["shares"] and "heard" not in r["strong"]
    assert r["unsure"]["heard"] == {"off": 4, "fits": 1}
    assert "disagree, average person" not in r["unsure"]
