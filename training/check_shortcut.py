"""
Asks whether one input alone passes the version 2 benchmark (docs/BENCHMARKS.md, section 5).

  python training/check_shortcut.py eval/contradiction/pairs_test.csv
"""
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

d = pd.read_csv(sys.argv[1])
w = 1 / d.groupby(["v_pol", "t_pol"]).label.transform("size")
print(f"{len(d)} pairs, {100 * (d.v_pol < 0).mean():.1f}% with an unhappy voice")
for name, col in (("benchmarked score", "score_v2_polarity"), ("words alone", "w_valence")):
    print(f"{name}: AUROC {roc_auc_score(d.label, d[col]):.3f}; four voice and word combinations counted equally {roc_auc_score(d.label, d[col], sample_weight=w):.3f}")
