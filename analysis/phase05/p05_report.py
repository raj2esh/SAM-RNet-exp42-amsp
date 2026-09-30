"""
Phase 0.5 report: assemble Step 0 / 2 / 3 / 4 tables into TABLES.md (verbatim tables only),
merge per-dataset outputs into detection.csv and gating_per_image.csv, run the Step 4
paired bootstrap contrasts.

Usage: python p05_report.py --out results/phase05 [--datasets CAMO COD10K NC4K]
"""
import os
import csv
import argparse

import numpy as np

from p05_common import REPO, STAGES, GATED_BY, bootstrap_contrast

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--datasets', nargs='+', default=['CAMO', 'COD10K', 'NC4K'])
args = ap.parse_args()
OUT = args.out
M3 = ['Sm', 'wFm', 'MAE']
L = []  # TABLES.md lines


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '—'
    return f'{x:.{nd}f}'


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def phase0_rows(ds):
    return {r['fname']: r for r in read_csv(os.path.join(REPO, 'results/phase0', ds, 't5_knockout_results.csv'))}


# ---------------- Step 0 ----------------
L.append('# Phase 0.5 tables\n')
L.append('## Step 0 — Outstanding Phase 0 results\n')
for name in ['step0_t7_final.txt', 'step0_kg_oracle_minus_g_oracle.txt']:
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        L.append(f'### {name}\n')
        L.append('```')
        L.append(open(p).read().rstrip())
        L.append('```\n')

L.append('### G_oracle rerun vs Phase 0 CSV (max |difference| over images, per metric)\n')
L.append('```')
L.append(f"{'Dataset':<8} {'N':>5} {'Variant':<16} {'max|ΔSm|':>10} {'max|ΔwFm|':>10} {'max|ΔMAE|':>10}")
for ds in args.datasets:
    p = os.path.join(OUT, f'gating_per_image_{ds}.csv')
    if not os.path.exists(p):
        continue
    ours = read_csv(p)
    ref = phase0_rows(ds)
    for v in ['base', 'G_oracle', 'G_soften_oracle']:
        diffs = {m: max(abs(float(r[f'{v}_{m}']) - float(ref[r['fname']][f'{v}_{m}'])) for r in ours) for m in M3}
        L.append(f"{ds:<8} {len(ours):>5} {v:<16} {diffs['Sm']:>10.2e} {diffs['wFm']:>10.2e} {diffs['MAE']:>10.2e}")
L.append('```\n')

# ---------------- Step 2 ----------------
tl = os.path.join(OUT, 'train_log.csv')
if os.path.exists(tl):
    rows = read_csv(tl)
    last = max(int(r['epoch']) for r in rows)
    L.append(f'## Step 2 — Probe training (final epoch = {last})\n')
    L.append('```')
    L.append(f"{'Epoch':>5} {'Head':>4} {'Loss(κ-w)':>10} {'Share t<0.5 (κ-w)':>18} {'Mean batch loss':>16} {'Total (mean over heads)':>24}")
    for r in rows:
        if int(r['epoch']) == last:
            L.append(f"{r['epoch']:>5} {r['head']:>4} {float(r['loss_kappa_weighted']):>10.5f} "
                     f"{float(r['share_t_lt_0.5_kappa_weighted']):>18.5f} {float(r['mean_batch_loss']):>16.5f} "
                     f"{float(r['total_loss_mean_over_heads']):>24.5f}")
    L.append('```\n')

# ---------------- Step 3 ----------------
det_rows = []
for ds in args.datasets:
    p = os.path.join(OUT, f'detection_{ds}.csv')
    if os.path.exists(p):
        det_rows += read_csv(p)
if det_rows:
    with open(os.path.join(OUT, 'detection.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
        w.writeheader()
        w.writerows(det_rows)
    L.append('## Step 3 — Wrong-pixel detection at P_k native resolution (Table A)\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Stage':<5} {'Score':<17} {'AUROC':>7} {'AP':>7} {'AUROC_conf':>10} {'AP_conf':>8} "
             f"{'N_px':>10} {'N_wrong':>9} {'N_conf':>10} {'N_wrong_conf':>12} {'Wrong∩conf/Wrong':>16}")
    for r in det_rows:
        L.append(f"{r['dataset']:<8} {r['stage']:<5} {r['score']:<17} {fmt(float(r['AUROC'])):>7} {fmt(float(r['AP'])):>7} "
                 f"{fmt(float(r['AUROC_conf'])):>10} {fmt(float(r['AP_conf'])):>8} {r['n_pixels']:>10} {r['n_wrong']:>9} "
                 f"{r['n_conf']:>10} {r['n_wrong_conf']:>12} {fmt(float(r['share_wrong_confident'])):>16}")
    L.append('```\n')

# ---------------- Step 4 ----------------
all_rows = []
tabB, tabS, tabC = [], [], []
for ds in args.datasets:
    p = os.path.join(OUT, f'gating_per_image_{ds}.csv')
    if not os.path.exists(p):
        continue
    rows = read_csv(p)
    ref = phase0_rows(ds)
    for r in rows:
        for m in M3:
            r[f'G_entropy_{m}'] = ref[r['fname']][f'G_entropy_{m}']
        r['G_entropy_mask_share'] = ref[r['fname']]['G_entropy_mask_share']
    all_rows += rows
    fc = np.load(os.path.join(OUT, f'fcurves_{ds}.npz'))
    assert list(fc['fnames']) == [r['fname'] for r in rows]

    def col(name):
        return np.array([float(r[name]) for r in rows])

    variants = ['base', 'G_probe', 'G_probe_random', 'soften_probe', 'G_entropy', 'G_oracle', 'G_soften_oracle']
    mask_col = {'G_probe': 'G_probe_mask_share', 'G_probe_random': 'G_probe_mask_share',
                'soften_probe': 'soften_probe_mask_share', 'G_entropy': 'G_entropy_mask_share',
                'G_oracle': 'G_oracle_mask_share'}
    for i, v in enumerate(variants):
        vals = [col(f'{v}_{m}').mean() for m in M3]
        mk = fmt(col(mask_col[v]).mean()) if v in mask_col else '—'
        if f'{v}_wrong_to_right' in rows[0]:
            w2r, r2w, net = (fmt(col(f'{v}_{s}').mean()) for s in ['wrong_to_right', 'right_to_wrong', 'net_fixed'])
        else:
            w2r = r2w = net = '—'
        if v in fc.files:
            curve = fc[v].mean(axis=0)
            mxf, mnf = fmt(curve.max()), fmt(curve.mean())
        else:
            mxf = mnf = '—'
        tabB.append(f"{ds if i == 0 else '':<8} {v:<16} {fmt(vals[0]):>7} {fmt(vals[1]):>7} {fmt(vals[2]):>7} {mk:>7} "
                    f"{w2r:>11} {r2w:>11} {net:>9} {mxf:>7} {mnf:>7}")
    for k in STAGES:
        tabS.append(f"{ds:<8} P{k}→gate of P{GATED_BY[k]} {fmt(col(f'G_probe_mask_share_P{k}').mean()):>10} "
                    f"{fmt(col(f'G_probe_random_mask_share_P{k}').mean()):>10}")
    tabS.append(f"{ds:<8} soften_probe union (GT res) {fmt(col('soften_probe_mask_share').mean()):>10}")

    for a, b in [('G_probe', 'base'), ('G_probe', 'G_probe_random'), ('G_probe', 'G_entropy'), ('soften_probe', 'base')]:
        for m in M3:
            mean, lo, hi, ex = bootstrap_contrast(col(f'{a}_{m}'), col(f'{b}_{m}'))
            tabC.append(f"{ds:<8} {a + ' − ' + b:<26} {m:<5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")

if all_rows:
    keys = []
    for r in all_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, 'gating_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    n_by_ds = {ds: sum(r['dataset'] == ds for r in all_rows) for ds in args.datasets}
    L.append(f'## Step 4 — Test-time gating (Table B), images per dataset: {n_by_ds}\n')
    L.append('Mask% = mean over images of the per-image mask share (G_probe / G_probe_random / G_entropy / G_oracle: '
             'mean over the 3 gated stages at gate resolution; soften_probe: union at GT resolution). '
             'Flip stats vs base at GT resolution. G_entropy per-image values from the Phase 0 CSVs. '
             'Max F / Mean F from the dataset-averaged plain F curve (256 thresholds, β² = 0.3).\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Variant':<16} {'Sm':>7} {'wFm':>7} {'MAE':>7} {'Mask%':>7} {'Wrong→Right':>11} "
             f"{'Right→Wrong':>11} {'NetFixed':>9} {'Max F':>7} {'Mean F':>7}")
    L += tabB
    L.append('```\n')
    L.append('### Step 4 — Mask share per stage\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Head → gated stage':<19} {'G_probe':>10} {'G_probe_random':>10}")
    L += tabS
    L.append('```\n')
    L.append('### Step 4 — Paired bootstrap contrasts (Table C; 10,000 resamples, seed 0)\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Contrast':<26} {'Metric':<5} {'Δ Mean':>7}   {'95% CI':<20}   Excl 0?")
    L += tabC
    L.append('```\n')

with open(os.path.join(OUT, 'TABLES.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')
print(f"wrote {os.path.join(OUT, 'TABLES.md')}")
