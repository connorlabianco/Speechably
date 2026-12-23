"""
Counts people's reactions to the labels in their own results (docs/STUDY.md, "Reactions in the results").
Reads feedback.json, saved from D1. People saw the label first and chose which lines to react to, so these
are leads for finding wrong labels. They are not an accuracy figure.

  python scripts/feedback_report.py [feedback.json]
"""
import json
import sys

from study_report import load

ORDER = ["strong", "possible", "match", "neutral", "fast", "unsure"]
FEWEST = 5      # fewer people than this say more about them than about the label


def report(d):
    out = {}
    for label in [k for k in ORDER if k in set(d.label)]:
        g = d[d.label.eq(label)]
        row = {"reactions": len(g), "people": int(g.trial.nunique()), "played the line first": int(g.played.sum())}
        if row["people"] >= FEWEST:
            # Each person counts once, however many lines they reacted to.
            if label != "unsure":
                row["disagree, average person"] = round(float(g.vote.eq("disagree").groupby(g.trial).mean().mean()), 3)
            row["heard"] = {k: int(v) for k, v in g.heard.value_counts().items()}
        else:
            row["shares"] = f"hidden until {FEWEST} people have reacted"
        out[label] = row
    return out


if __name__ == "__main__":
    data = load(sys.argv[1] if len(sys.argv) > 1 else "feedback.json")
    if not len(data):
        sys.exit("No reactions yet.")
    print("Reactions given after seeing the label. Not a measure of accuracy.")
    print(json.dumps(report(data), indent=1))
