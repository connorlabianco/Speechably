"""
Turns listeners' answers about the everyday clips into labels made by people only (docs/STUDY.md).

  labels_people.csv     one row per clip. It holds no model score, and not even whether the model had picked the clip.
                        Rows in the "test" half of reports/clip_split.json are for testing a model, the others may train one.

  python scripts/study_labels.py --phase pilot     # from the tables that scripts/study_report.py also reads
  python scripts/study_labels.py                   # main phase, once its planned number of listeners is in

A clip needs 5 listeners who gave a clear answer. It is "off" or "fits" if at least 3 in 4 of them agree,
and "people disagree" otherwise. Such clips are never forced to a label and never used for training.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_report import PLAN, both, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FEWEST, AGREE = 5, 0.75


def clean(trials, answers, phases):
    """Everyday clips rated by people who had not taken part before and did not miss both known clips."""
    t = trials[trials.phase.isin(phases) & ~trials.returning_visitor.astype(bool)]
    a = answers[answers.trial.isin(t.id) & answers.source.eq("tutorial")]
    k = a[a.kind.eq("known")]
    ok = k.answer.eq(np.where(k.score > 0, "off", "fits")).groupby(k.trial).agg(["sum", "size"])
    careless = ok.index[(ok["size"] == 2) & (ok["sum"] == 0)]
    known = dict(answers=len(k), right=round(float(k.answer.eq(np.where(k.score > 0, "off", "fits")).mean()), 3) if len(k) else None)
    return a[~a.kind.eq("known") & ~a.trial.isin(careless)], len(careless), known


def people(a, split):
    """One row per clip from answers alone."""
    n = pd.crosstab(a["item"], a.answer).reindex(columns=["off", "fits", "unsure"], fill_value=0)
    clear = n.off + n.fits
    share = n.off / clear.where(clear > 0)
    label = np.select([clear < FEWEST, share >= AGREE, share <= 1 - AGREE], ["too few answers", "off", "fits"], "people disagree")
    d = n.assign(share_off=share.round(3), label=label)
    d.insert(0, "split", [split.get(i, "unknown") for i in d.index])
    return d.rename_axis("clip").reset_index()


def build(trials, answers, split, phase="main", plan=None):
    if phase == "main":      # labels per clip would give the study's result away before it is finished
        want = (plan or {}).get("listeners")
        main = trials[trials.phase.eq("main") & ~trials.returning_visitor.astype(bool)]
        have = len(both(answers[answers.trial.isin(main.id) & answers.source.eq("tutorial")], "pick", "random"))
        if not want or have < want:
            raise SystemExit(f"{have} listeners so far, {want or 'no number'} planned. Labels stay hidden until the study is complete.")
    a, careless, known = clean(trials, answers, ["pilot", "main"] if phase == "main" else [phase])
    if a.version.nunique() > 1:
        raise SystemExit(f"Answers from several model versions are mixed: {sorted(a.version.unique())}.")
    d = people(a, split)
    if d.split.eq("unknown").any():
        raise SystemExit("Some clips are not in reports/clip_split.json. Assign them, by whole speakers, before reading any label.")
    return d, dict(clips=len(d), labels=d.label.value_counts().to_dict(), left_out_missed_both_known=careless, known_clips=known)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--phase", default="main", choices=["pilot", "main"])
    x = ap.parse_args()
    read = lambda *p: json.load(open(os.path.join(ROOT, *p)))  # noqa: E731
    trials, answers = (load(f"{x.dir}/{k}.json") for k in ("trials", "answers"))
    if not len(answers):
        sys.exit("No answers recorded yet.")
    d, info = build(trials, answers, read("reports", "clip_split.json"), x.phase, json.load(open(PLAN)))
    d.to_csv(f"{x.dir}/labels_people.csv", index=False)
    print(json.dumps(info, indent=1))
