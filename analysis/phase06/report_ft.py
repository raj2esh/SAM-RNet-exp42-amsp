"""
Phase 0.6 report -> TABLES.md (verbatim tables only), merged per_image_<TAG>.csv files.
Tags: Exp42 (unmodified start checkpoint, reference), FT0 / FT-A / FT-E (epoch-40 student
checkpoint, i.e. what Train.py saves as Net_epoch_N.pth) and *_ema (epoch-40 EMA teacher, the
network type Exp.42's own Net_epoch_best.pth holds).

  python report_ft.py --out results/phase06 [--datasets CAMO COD10K NC4K] [--logs_dir results/phase06]
"""
import os
import csv
import argparse

import numpy as np
import torch

from trust_decoder import REPO, SRC_STAGES
from p05_common import bootstrap_contrast

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--datasets', nargs='+', default=['CAMO', 'COD10K', 'NC4K'])
ap.add_argument('--ckpt_root', default='snapshots/phase06')
ap.add_argument('--epochs', type=int, default=40)
args = ap.parse_args()
OUT = args.out
ARMS = ['FT0', 'FT-A', 'FT-E']
TAGS = ['Exp42'] + ARMS + [a + '_ema' for a in ARMS]
M3 = ['Sm', 'wFm', 'MAE']
L = ['# Phase 0.6 tables\n']


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def f4(x):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.4f}'


# ---- Step 3 checks ----
p = os.path.join(OUT, 'checks.txt')
if os.path.exists(p):
    L += ['## Step 3 — Checks\n', '```', open(p).read().rstrip(), '```\n']

# ---- final-epoch training logs ----
L.append('## Final-epoch training logs (mean over the epoch\'s steps)\n')
for arm in ARMS:
    p = os.path.join(OUT, f'train_log_{arm}.csv')
    if not os.path.exists(p):
        continue
    rows = read_csv(p)
    last = rows[-1]
    L.append(f'### {arm} (epoch {last["epoch"]})\n')
    L.append('```')
    for k, v in last.items():
        L.append(f'{k:<24} {v}')
    L.append('```\n')

# ---- per-image loading ----
data = {}   # (tag, ds) -> {fname: row}
curves = {}
for tag in TAGS:
    merged = []
    for ds in args.datasets:
        p = os.path.join(OUT, f'per_image_{tag}_{ds}.csv')
        if not os.path.exists(p):
            continue
        rows = read_csv(p)
        merged += rows
        data[(tag, ds)] = {r['fname']: r for r in rows}
        fc = np.load(os.path.join(OUT, f'fcurve_{tag}_{ds}.npz'))
        curves[(tag, ds)] = fc['curves'].mean(axis=0)
    if merged:
        with open(os.path.join(OUT, f'per_image_{tag}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
            w.writeheader()
            w.writerows(merged)

# ---- metric table ----
L.append('## Metrics (base inference, 448, output index 4; dataset means; Max F / Mean F from the '
         'dataset-averaged plain F curve, 256 thresholds, β² = 0.3)\n')
L.append('```')
L.append(f"{'Model':<10} {'Dataset':<8} {'N':>5} {'Sm':>7} {'wFm':>7} {'MAE':>7} {'Em':>7} {'Max F':>7} {'Mean F':>7}")
for tag in TAGS:
    for ds in args.datasets:
        if (tag, ds) not in data:
            continue
        rows = list(data[(tag, ds)].values())
        vals = [np.mean([float(r[m]) for r in rows]) for m in ['Sm', 'wFm', 'MAE', 'Em']]
        c = curves[(tag, ds)]
        L.append(f"{tag:<10} {ds:<8} {len(rows):>5} " + ' '.join(f'{v:>7.4f}' for v in vals)
                 + f" {c.max():>7.4f} {c.mean():>7.4f}")
L.append('```\n')

# ---- bootstrap contrasts ----
L.append('## Paired bootstrap contrasts (10,000 resamples, seed 0; per-image pairs by filename; '
         '"base" = Exp.42 per-image values from results/phase0/<DS>/t5_knockout_results.csv)\n')
L.append('```')
L.append(f"{'Dataset':<8} {'Contrast':<24} {'Metric':<6} {'N':>5} {'Δ Mean':>8}   {'95% CI':<20}   Excl 0?")
for suffix in ['', '_ema']:
    for ds in args.datasets:
        base = {r['fname']: r for r in read_csv(os.path.join(REPO, 'results/phase0', ds, 't5_knockout_results.csv'))}
        for a, b in [('FT-A', 'FT0'), ('FT-A', 'FT-E'), ('FT-E', 'FT0'), ('FT0', 'base')]:
            ta = a + suffix
            if (ta, ds) not in data:
                continue
            A = data[(ta, ds)]
            if b == 'base':
                B = {k: {m: v[f'base_{m}'] for m in M3} for k, v in base.items()}
                tb = 'Exp.42 base'
            else:
                tb = b + suffix
                if (tb, ds) not in data:
                    continue
                B = data[(tb, ds)]
            keys = sorted(set(A) & set(B))
            for m in M3:
                mean, lo, hi, ex = bootstrap_contrast([float(A[k][m]) for k in keys], [float(B[k][m]) for k in keys])
                L.append(f"{ds:<8} {ta + ' − ' + tb:<24} {m:<6} {len(keys):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")
L.append('```\n')

# ---- final gammas ----
L.append(f'## Final gamma_k = sigmoid(beta_k) (epoch-{args.epochs} checkpoints; init sigmoid(-4) = 0.017986)\n')
L.append('```')
L.append(f"{'Arm':<10} {'gamma_P4 (gate of P3)':>22} {'gamma_P3 (gate of P2)':>22} {'gamma_P2 (gate of P1)':>22}")
for arm in ['FT-A', 'FT-E']:
    for suffix in ['', '_ema']:
        p = os.path.join(REPO, args.ckpt_root, arm, f'Net_epoch_{args.epochs}{suffix}.pth')
        if not os.path.exists(p):
            continue
        sd = torch.load(p, map_location='cpu')
        g = []
        for k in SRC_STAGES:
            key = [x for x in sd if x.endswith(f'decoder.betas.{k}')][0]
            g.append(float(torch.sigmoid(sd[key])))
        L.append(f"{arm + suffix:<10} {g[0]:>22.6f} {g[1]:>22.6f} {g[2]:>22.6f}")
L.append(f"{'FT0':<10} {'— (no gate wrapper)':>22}")
L.append('```\n')

# ---- FT-A detection ----
for tag in ['FT-A', 'FT-A_ema']:
    rows = []
    for ds in args.datasets:
        p = os.path.join(OUT, f'detection_{tag}_{ds}.csv')
        if os.path.exists(p):
            rows += read_csv(p)
    if not rows:
        continue
    L.append(f'## {tag}: wrong-pixel detection at P_k native resolution (fine-tuned heads and network)\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Stage':<5} {'Score':<17} {'AUROC':>7} {'AP':>7} {'AUROC_conf':>10} {'AP_conf':>8} "
             f"{'N_px':>10} {'N_wrong':>9} {'N_conf':>10} {'N_wrong_conf':>12} {'Wrong∩conf/Wrong':>16}")
    for r in rows:
        L.append(f"{r['dataset']:<8} {r['stage']:<5} {r['score']:<17} {f4(float(r['AUROC'])):>7} {f4(float(r['AP'])):>7} "
                 f"{f4(float(r['AUROC_conf'])):>10} {f4(float(r['AP_conf'])):>8} {r['n_pixels']:>10} {r['n_wrong']:>9} "
                 f"{r['n_conf']:>10} {r['n_wrong_conf']:>12} {f4(float(r['share_wrong_confident'])):>16}")
    L.append('```\n')

# ---- EPR / EIR ----
L.append('## EPR / EIR of decoder stages relative to P1 (T4 definition: per image at GT resolution, '
         'EPR = P(P1 wrong | stage wrong), EIR = P(P1 wrong | stage right); mean over images)\n')
L.append('```')
L.append(f"{'Model':<10} {'Dataset':<8} {'P4 EPR':>8} {'P4 EIR':>8} {'P3 EPR':>8} {'P3 EIR':>8} {'P2 EPR':>8} {'P2 EIR':>8}")
for tag in TAGS:
    for ds in args.datasets:
        if (tag, ds) not in data:
            continue
        rows = list(data[(tag, ds)].values())
        vals = []
        for k in SRC_STAGES:
            vals += [np.mean([float(r[f'P{k}_epr']) for r in rows]), np.mean([float(r[f'P{k}_eir']) for r in rows])]
        L.append(f"{tag:<10} {ds:<8} " + ' '.join(f'{v:>8.4f}' for v in vals))
L.append('```\n')

with open(os.path.join(OUT, 'TABLES.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')
print(f"wrote {os.path.join(OUT, 'TABLES.md')}")
