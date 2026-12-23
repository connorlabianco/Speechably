"""
How many people the coach A/B test needs (docs/COACH_TEST.md): simulated false alarms and power at the 5% level.

  python scripts/coach_power.py

Each person asks one to eight questions and rates some of the replies. People differ in how many questions they ask,
how often they rate and how easily they are pleased. The rates are assumptions until the pilot.
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(1)
PLAIN = 0.60          # share of rated replies that get a thumbs up without notes
WITH = (0.60, 0.70, 0.75, 0.80)


def group(n, up, rated, spread=8):
    """Net helpful rate of n people. spread: smaller means people differ more."""
    asked = np.minimum(1 + rng.poisson(1.5, n), 8)
    votes = rng.binomial(asked, rng.beta(rated * spread, (1 - rated) * spread, n))
    good = rng.binomial(votes, rng.beta(up * spread, (1 - up) * spread, n))
    return (2 * good - votes) / asked


def power(up, n, rated, reps=4000):
    """n: people in both groups together."""
    return np.mean([stats.ttest_ind(group(n // 2, up, rated), group(n // 2, PLAIN, rated), equal_var=False).pvalue < 0.05 for _ in range(reps)])


if __name__ == "__main__":
    print("thumbs up among rated replies, without notes 60%, with notes:", *(f"{u:.0%}" for u in WITH))
    for rated in (0.3, 0.5, 0.7):
        for n in (100, 200, 400, 800):
            print(f"{rated:.0%} of replies rated, {n} people:", *(f"{power(u, n, rated):.2f}" for u in WITH), flush=True)
