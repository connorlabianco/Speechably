"""
How many people the listening study needs (docs/STUDY.md): simulated false alarms and power at the 5% level.

  python scripts/study_power.py

Listeners rate one picked and one random clip each, ratings stay even across clips, and both people and clips
differ in how readily a line sounds "off". Own talk: each person rates two new flags and one random line.
"""
import math

import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(1)
grid = np.random.default_rng(0).normal(size=20000)
RATES = [(0.3, 0.3), (0.5, 0.2), (0.4, 0.2), (0.3, 0.2)]


def sig(x):
    return 1 / (1 + np.exp(-x))


def base(p, sd):
    """The logit that gives an average rate of p once people and clips vary."""
    return optimize.brentq(lambda b: sig(b + sd * grid).mean() - p, -12, 12)


def listeners(p1, p2, n, clips, clip_sd, person_sd=0.5, reps=2000):
    b, hits = [base(p, math.hypot(clip_sd, person_sd)) for p in (p1, p2)], 0
    for _ in range(reps):
        person, means = rng.normal(0, person_sd, n), []
        for k in (0, 1):
            c = np.concatenate([rng.permutation(clips) for _ in range(n // clips + 1)])[:n]
            off = rng.random(n) < sig(b[k] + rng.normal(0, clip_sd, clips)[c] + person)
            count = np.bincount(c, minlength=clips)
            means.append(np.bincount(c, off, minlength=clips)[count > 0] / count[count > 0])
        hits += stats.ttest_ind(*means, equal_var=False).pvalue < 0.05
    return hits / reps


def own_talk(p1, p2, n, person_sd=0.7, reps=3000):
    b, hits = [base(p, person_sd) for p in (p1, p2)], 0
    for _ in range(reps):
        person = rng.normal(0, person_sd, n)
        gap = (rng.random((2, n)) < sig(b[0] + person)).mean(0) - (rng.random(n) < sig(b[1] + person))
        hits += gap.std() > 0 and stats.ttest_1samp(gap, 0).pvalue < 0.05
    return hits / reps


if __name__ == "__main__":
    print("columns: 30% v 30% (false alarms), 50% v 20%, 40% v 20%, 30% v 20%")
    for clips in (28, 60, 120):
        for sd in (0.7, 1.2):
            for n in (40, 80, 150, 300, 600):
                if n >= 0.6 * clips:
                    print(f"{clips} clips a kind, clip sd {sd}, {n} listeners:", *(f"{listeners(*r, n, clips, sd):.2f}" for r in RATES), flush=True)
    for n in (20, 30, 50, 100, 200, 400):
        print(f"own talk, {n} people:", *(f"{own_talk(*r, n):.2f}" for r in RATES), flush=True)
