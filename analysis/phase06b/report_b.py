"""Phase 0.6b report -> results/phase06b/TABLES.md (verbatim tables only)."""
import os
import csv
import subprocess

import numpy as np

import fixed_gate  # noqa: F401  (sys.path)
from trust_decoder import REPO, SRC_STAGES
from p05_common import bootstrap_contrast

OUT = os.path.join(REPO, 'results/phase06b')
P06 = os.path.join(REPO, 'results/phase06')
DS = ['CAMO', 'COD10K', 'NC4K']
L = ['# Phase 0.6b tables\n']


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load(tag):
    """(tag, ds) -> ({fname: row}, mean F curve); Phase 0.6 tags read from results/phase06."""
    got = {}
    for ds in DS:
        for d in (OUT, P06):
            p = os.path.join(d, f'per_image_{tag}_{ds}.csv')
            if os.path.exists(p):
                rows = read_csv(p)
                curve = np.load(os.path.join(d, f'fcurve_{tag}_{ds}.npz'))['curves'].mean(axis=0)
                got[ds] = ({r['fname']: r for r in rows}, curve)
                break
    return got


def metric_table(tags, title):
    L.append(f'## {title}\n')
    L.append('```')
    L.append(f"{'Model':<12} {'Dataset':<8} {'N':>5} {'Sm':>7} {'wFm':>7} {'MAE':>7} {'Em':>7} {'Max F':>7} {'Mean F':>7}")
    for tag in tags:
        d = load(tag)
        for ds in DS:
            if ds not in d:
                continue
            rows, c = d[ds]
            v = [np.mean([float(r[m]) for r in rows.values()]) for m in ['Sm', 'wFm', 'MAE', 'Em']]
            L.append(f"{tag:<12} {ds:<8} {len(rows):>5} " + ' '.join(f'{x:>7.4f}' for x in v)
                     + f" {c.max():>7.4f} {c.mean():>7.4f}")
    L.append('```\n')


def contrast_table(pairs, metrics, title):
    L.append(f'## {title}\n')
    L.append('```')
    L.append(f"{'Dataset':<8} {'Contrast':<28} {'Metric':<6} {'N':>5} {'Δ Mean':>8}   {'95% CI':<20}   Excl 0?")
    for a, b in pairs:
        A, B = load(a), load(b)
        for ds in DS:
            if ds not in A or ds not in B:
                continue
            ra, rb = A[ds][0], B[ds][0]
            keys = sorted(set(ra) & set(rb))
            for m in metrics:
                mean, lo, hi, ex = bootstrap_contrast([float(ra[k][m]) for k in keys], [float(rb[k][m]) for k in keys])
                L.append(f"{ds:<8} {a + ' − ' + b:<28} {m:<6} {len(keys):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")
    L.append('```\n')


# ---- 1. checkpoint check ----
L.append('## 1. Checkpoint check\n')
L.append('### ls -la snapshots/SAM_RNet_Exp42/\n')
L.append('```')
L.append(subprocess.run(['ls', '-la', '--time-style=long-iso', os.path.join(REPO, 'snapshots/SAM_RNet_Exp42')],
                        capture_output=True, text=True).stdout.rstrip())
L.append('```\n')
log = open(os.path.join(REPO, 'snapshots/SAM_RNet_Exp42/log.log')).read().splitlines()
val = [x for x in log if 'Val Info' in x]
best_lines = [x for x in val if 'Epoch:64 ' in x]
lr_lines = [x for x in log if 'current lr' in x]
L.append('### Exp.42 training log (snapshots/SAM_RNet_Exp42/log.log)\n')
L.append('```')
L.append(f'Val Info lines: {len(val)}; ">>> current lr" lines: {len(lr_lines)}')
L.append('Line where Epoch == bestEpoch for the last time (Net_epoch_best.pth written at this epoch):')
L += [x.strip() for x in best_lines]
L.append('Last Val Info line:')
L.append(val[-1].strip())
L.append('Last two ">>> current lr" lines (logged at the start of epochs 174 and 175):')
L += [x.strip() for x in lr_lines[-2:]]
last_ep = [x for x in log if 'Step [0504/0504]' in x][-1]
L.append('Last completed-epoch step line:')
L.append(last_ep.strip()[:200])
L.append('```\n')
L.append('### Train.py LR schedule replay (analysis/phase06b/lr_replay.py)\n')
L.append('```')
L.append(open(os.path.join(OUT, 'lr_replay.txt')).read().rstrip())
L.append('```\n')
metric_table(['Exp42', 'Exp42_e160'], 'Net_epoch_best.pth (tag Exp42) vs Net_epoch_160.pth (latest; tag Exp42_e160), base inference')
contrast_table([('Exp42_e160', 'Exp42')], ['Sm', 'wFm', 'MAE', 'Em'],
               'Bootstrap Net_epoch_160 − Net_epoch_best (10,000 resamples, seed 0)')

# ---- 2. training logs ----
L.append('## 2. Final-epoch training logs (mean over the epoch\'s steps)\n')
for arm in ['FT-Af', 'FT-Ef']:
    p = os.path.join(OUT, f'train_log_{arm}.csv')
    if os.path.exists(p):
        last = read_csv(p)[-1]
        L.append(f'### {arm} (epoch {last["epoch"]})\n')
        L.append('```')
        L += [f'{k:<24} {v}' for k, v in last.items()]
        L.append('```\n')

# ---- 3. metrics + contrasts ----
metric_table(['Exp42', 'FT-Af_e0', 'FT-Ef_e0', 'FT0', 'FT-Af', 'FT-Ef', 'FT0_ema', 'FT-Af_ema', 'FT-Ef_ema'],
             '3. Metrics (base inference, 448, output index 4; FT0 / FT0_ema from Phase 0.6; *_e0 = epoch 0, before any update)')
contrast_table([('FT-Af', 'FT0'), ('FT-Af', 'FT-Ef'), ('FT-Ef', 'FT0')], ['Sm', 'wFm', 'MAE'],
               '3. Bootstrap contrasts — student (10,000 resamples, seed 0)')
contrast_table([('FT-Af_ema', 'FT0_ema'), ('FT-Af_ema', 'FT-Ef_ema'), ('FT-Ef_ema', 'FT0_ema')], ['Sm', 'wFm', 'MAE'],
               '3. Bootstrap contrasts — EMA teacher (10,000 resamples, seed 0)')

# ---- FT-Af detection + EPR/EIR ----
for tag in ['FT-Af_e0', 'FT-Af', 'FT-Af_ema']:
    rows = []
    for ds in DS:
        p = os.path.join(OUT, f'detection_{tag}_{ds}.csv')
        if os.path.exists(p):
            rows += read_csv(p)
    if rows:
        L.append(f'## {tag}: wrong-pixel detection at P_k native resolution\n')
        L.append('```')
        L.append(f"{'Dataset':<8} {'Stage':<5} {'Score':<17} {'AUROC':>7} {'AP':>7} {'AUROC_conf':>10} {'AP_conf':>8} {'Wrong∩conf/Wrong':>16}")
        for r in rows:
            L.append(f"{r['dataset']:<8} {r['stage']:<5} {r['score']:<17} {float(r['AUROC']):>7.4f} {float(r['AP']):>7.4f} "
                     f"{float(r['AUROC_conf']):>10.4f} {float(r['AP_conf']):>8.4f} {float(r['share_wrong_confident']):>16.4f}")
        L.append('```\n')

L.append('## EPR / EIR of decoder stages relative to P1 (T4 definition; mean over images)\n')
L.append('```')
L.append(f"{'Model':<12} {'Dataset':<8} {'P4 EPR':>8} {'P4 EIR':>8} {'P3 EPR':>8} {'P3 EIR':>8} {'P2 EPR':>8} {'P2 EIR':>8}")
for tag in ['Exp42', 'Exp42_e160', 'FT-Af_e0', 'FT-Ef_e0', 'FT0', 'FT-Af', 'FT-Ef', 'FT0_ema', 'FT-Af_ema', 'FT-Ef_ema']:
    d = load(tag)
    for ds in DS:
        if ds in d:
            rows = list(d[ds][0].values())
            v = []
            for k in SRC_STAGES:
                v += [np.mean([float(r[f'P{k}_epr']) for r in rows]), np.mean([float(r[f'P{k}_eir']) for r in rows])]
            L.append(f"{tag:<12} {ds:<8} " + ' '.join(f'{x:>8.4f}' for x in v))
L.append('```\n')

with open(os.path.join(OUT, 'TABLES.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')
print(f"wrote {os.path.join(OUT, 'TABLES.md')}")
