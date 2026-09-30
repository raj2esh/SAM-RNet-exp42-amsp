"""
Phase 0.5 Step 2 -- train three reliability heads on the frozen Exp.42 network using weak
targets only (raw scribbles + AMSP Mask/Confidence). No GT is read.

Usage:
  python p05_probe.py --out results/phase05            # full: 20 epochs, all 4038 images
  python p05_probe.py --out results/phase05/smoke --epochs 1 --limit 200
"""
import os
import sys
import csv
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from p05_common import (REPO, STAGES, TRAIN_ROOTS, INPUT_SIZE, seed_all, load_frozen_model,
                        model_checksum, u_entropy, Heads, StageCapture)
from utils.data_val import PolypObjDataset_scribble_conf  # the dataset class Train.py uses
from spa_losses import make_strong_aug                     # Train.py's strong-aug view

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--batchsize', type=int, default=8)
ap.add_argument('--num_workers', type=int, default=8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

seed_all(0)
device = 'cuda'
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

model = load_frozen_model(device)
ck_before = model_checksum(model)
cap = StageCapture(model)
heads = Heads().to(device)
opt = torch.optim.AdamW(heads.parameters(), lr=1e-3, weight_decay=1e-4)

ds = PolypObjDataset_scribble_conf(TRAIN_ROOTS['image_root'], TRAIN_ROOTS['gt_root'],
                                   TRAIN_ROOTS['scribble_root'], TRAIN_ROOTS['conf_root'],
                                   trainsize=INPUT_SIZE)
print(f"dataset size after filter_files: {len(ds)} (scribbles {len(ds.scribbles)}, confs {len(ds.confs)})")
assert len(ds.images) == len(ds.gts) == len(ds.scribbles) == len(ds.confs)
if args.limit:
    ds = Subset(ds, list(range(args.limit)))
g = torch.Generator()
g.manual_seed(0)
loader = DataLoader(ds, batch_size=args.batchsize, shuffle=True, num_workers=args.num_workers,
                    pin_memory=True, drop_last=True, generator=g)

log_path = os.path.join(args.out, 'train_log.csv')
fields = ['epoch', 'head', 'loss_kappa_weighted', 'share_t_lt_0.5_kappa_weighted',
          'mean_batch_loss', 'total_loss_mean_over_heads', 'kappa_sum', 'n_scribble_px',
          'n_nonstandard_scribble_px', 'seconds']
with open(log_path, 'w', newline='') as f:
    csv.writer(f).writerow(fields)

print(f"{'epoch':>5} {'head':>4} {'loss(κ-w)':>10} {'share t<0.5 (κ-w)':>18} {'mean batch loss':>16} {'total':>8}")
for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    model.eval()  # whole model stays in eval (BN frozen)
    heads.train()
    acc = {k: dict(wl=0.0, kap=0.0, wlow=0.0, bl=0.0) for k in STAGES}
    tot_batch, n_batches, n_scr, n_odd = 0.0, 0, 0, 0
    for images, gts, scribble, _gt_small, conf in loader:
        images = images.to(device, non_blocking=True)
        mask = gts.to(device).float()                    # (B,1,H,W) AMSP Mask in [0,1]
        scribble = scribble.to(device).unsqueeze(1)      # raw undilated: -1 unl, 0 bg, 1 fg
        conf = conf.to(device).unsqueeze(1).float()      # [0,1]
        images_strong = make_strong_aug(images)
        with torch.no_grad():
            model(images_strong)
            caps = {k: (cap.out[k][0].detach(), cap.out[k][1].detach()) for k in STAGES}

        fg = scribble == 1
        bg = scribble == 0
        on_scr = fg | bg
        n_scr += int(on_scr.sum())
        n_odd += int(((scribble != -1) & ~on_scr).sum())
        y_ref = torch.where(fg, torch.ones_like(mask), torch.where(bg, torch.zeros_like(mask), mask))
        kappa = torch.where(on_scr, torch.ones_like(mask), conf * (1 - u_entropy(mask)))
        ksum = kappa.sum()

        losses = []
        for k in STAGES:
            d_k, p_k = caps[k]
            r = heads(k, d_k, p_k)
            r_up = F.interpolate(r, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)
            with torch.no_grad():
                p_up = torch.sigmoid(F.interpolate(p_k, size=(INPUT_SIZE, INPUT_SIZE),
                                                   mode='bilinear', align_corners=False))
                t = 1 - (p_up - y_ref).abs()
            bce = F.binary_cross_entropy(r_up, t, reduction='none')
            wl = (kappa * bce).sum()
            loss_k = wl / ksum
            losses.append(loss_k)
            a = acc[k]
            a['wl'] += float(wl.detach())
            a['kap'] += float(ksum)
            a['wlow'] += float((kappa * (t < 0.5).float()).sum())
            a['bl'] += float(loss_k.detach())
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot_batch += float(loss.detach())
        n_batches += 1

    secs = time.time() - t0
    total = tot_batch / n_batches
    with open(log_path, 'a', newline='') as f:
        w = csv.writer(f)
        for k in STAGES:
            a = acc[k]
            row = [epoch, f'P{k}', a['wl'] / a['kap'], a['wlow'] / a['kap'], a['bl'] / n_batches,
                   total, a['kap'], n_scr, n_odd, round(secs, 1)]
            w.writerow(row)
            print(f"{epoch:>5} {'P' + str(k):>4} {row[2]:>10.5f} {row[3]:>18.5f} {row[4]:>16.5f} {total:>8.5f}")
    sys.stdout.flush()

ck_after = model_checksum(model)
print(f"Exp.42 parameter checksum before={ck_before:.6f} after={ck_after:.6f} identical={ck_before == ck_after}")
assert ck_before == ck_after
torch.save(heads.state_dict(), os.path.join(args.out, 'heads.pth'))
print(f"saved {os.path.join(args.out, 'heads.pth')}")
