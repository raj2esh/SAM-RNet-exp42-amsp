"""
Step 0 supplement: KG_oracle - G_oracle (not part of analysis/phase0/t7_final.py) from the
Phase 0 per-image CSVs. Paired bootstrap, 10,000 resamples, seed 0, Sm / wFm / MAE.
"""
import os
import csv
import numpy as np

from p05_common import REPO, bootstrap_contrast

CONTRASTS = [('KG_oracle', 'G_oracle')]

print(f"{'Dataset':<8} {'Contrast':<24} {'Metric':<6} {'N':>5} {'Δ Mean':>9}  {'95% CI':<22} Excl 0?")
for ds in ['CAMO', 'COD10K', 'NC4K']:
    with open(os.path.join(REPO, 'results/phase0', ds, 't5_knockout_results.csv')) as f:
        rows = list(csv.DictReader(f))
    for a, b in CONTRASTS:
        for m in ['Sm', 'wFm', 'MAE']:
            va = [float(r[f'{a}_{m}']) for r in rows]
            vb = [float(r[f'{b}_{m}']) for r in rows]
            mean, lo, hi, ex = bootstrap_contrast(va, vb)
            print(f"{ds:<8} {a + ' - ' + b:<24} {m:<6} {len(va):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]  {ex}")
