"""
Phase 0.6 fine-tuning -- a copy of Train.py (Exp.42 recipe, as launched by run_train_exp42_amsp.py)
with only these changes, selected by --arm {FT0, FT-A, FT-E}:
  1. start from snapshots/SAM_RNet_Exp42/Net_epoch_best.pth (strict=True); EMA teacher = exact copy
     of the loaded student (decay 0.999 as in Train.py);
  2. 40 epochs; constant LR = 0.1 x Train.py initial LR (1e-4 -> 1e-5), Adam, weight decay 1e-4;
     consistency weight constant 1.0 from the first epoch;
  3. extra parameter groups: beta_k (FT-A, FT-E) Adam lr 1e-3 wd 0; heads (FT-A) lr 1e-4 wd 1e-4;
  4. FT-A: + L_rel (weight 1.0) training the reliability heads;
  5. no test-set validation / best-epoch logic; epoch-40 checkpoint saved (student and EMA teacher,
     including heads and betas);
  6. per-epoch CSV log of every loss term, gamma_k, FT-A kappa-weighted share of t < 0.5 per head.
Everything else (data, joint + strong augmentation, loss terms and weights, UAL schedule, gradient
clipping, EMA update, DataParallel wrapper, batch 8, 448) follows Train.py.
"""
import os
import sys
import csv
import copy
import time
import logging
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, Subset

from trust_decoder import REPO, build_model, param_groups, SRC_STAGES, u_entropy
sys.path.insert(0, os.path.join(REPO, 'analysis', 'phase05'))
from p05_common import TRAIN_ROOTS, seed_all  # noqa: E402  (re-rooted training data paths)

from utils.data_val import PolypObjDataset_scribble_conf                     # noqa: E402
from utils.utils import clip_gradient, get_coef, cal_ual                     # noqa: E402
from spa_losses import (build_tier_masks_gpu, masked_bce_iou, compute_boundary_band,  # noqa: E402
                        masked_boundary_loss, make_strong_aug, update_teacher)

# Train.py / run_train_exp42_amsp.py hyper-parameters (unchanged unless noted)
TRAINSIZE = 448
BATCHSIZE = 8
CLIP = 0.5
ANCHOR_DILATE_RADIUS = 3
LAMBDA1 = 1.0
BOUNDARY_BAND_RADIUS = 8
LAMBDA2 = 5.0
EMA_DECAY = 0.999
TRAIN_PY_LR = 1e-4            # Train.py --lr default (not overridden by the Exp.42 launcher)
LR = 0.1 * TRAIN_PY_LR        # change 2
CONSISTENCY_W = 1.0           # change 2 (final Exp.42 value, constant)
EPOCHS = 40                   # change 2


def boundary_density_weight(mask):
    """Train.py:boundary_density_weight (Exp.26 eq.6 weight), verbatim."""
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)


def make_loader(limit=0, num_workers=8):
    ds = PolypObjDataset_scribble_conf(TRAIN_ROOTS['image_root'], TRAIN_ROOTS['gt_root'],
                                       TRAIN_ROOTS['scribble_root'], TRAIN_ROOTS['conf_root'],
                                       trainsize=TRAINSIZE)
    assert len(ds.images) == len(ds.gts) == len(ds.scribbles) == len(ds.confs) == 4038
    if limit:
        ds = Subset(ds, list(range(limit)))
    g = torch.Generator()
    g.manual_seed(0)
    return DataLoader(ds, batch_size=BATCHSIZE, shuffle=True, num_workers=num_workers,
                      pin_memory=True, drop_last=True, generator=g)


def build(arm, device):
    student = build_model(arm).to(device)
    student.set_backbone_trainable(True)   # Exp.42 state after its epoch-25 unfreeze
    model = torch.nn.DataParallel(student, device_ids=[0])
    teacher = copy.deepcopy(model.module).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    exp42, betas, heads = param_groups(model.module, arm)
    groups = [{'params': exp42, 'lr': LR, 'weight_decay': 1e-4, 'name': 'exp42'}]
    if betas:
        groups.append({'params': betas, 'lr': 1e-3, 'weight_decay': 0.0, 'name': 'beta'})
    if heads:
        groups.append({'params': heads, 'lr': 1e-4, 'weight_decay': 1e-4, 'name': 'heads'})
    optimizer = torch.optim.Adam(groups)
    return model, teacher, optimizer


def compute_losses(model, teacher, batch, arm, i, total_step, device):
    """Train.py train() loss block (unchanged) + FT-A L_rel. Returns dict of terms (tensors) and stats."""
    images, gts, scribble, gt_smalls, conf = batch
    images = images.to(device)
    gts = gts.to(device)
    scribble = scribble.to(device)
    conf = conf.to(device).unsqueeze(1)

    images_strong = make_strong_aug(images)
    preds = model(images_strong)
    ual_coef = get_coef(iter_percentage=i / total_step, method='cos')
    ual_loss = cal_ual(seg_logits=preds[4], seg_gts=gts) * ual_coef

    with torch.no_grad():
        teacher_preds = teacher(images)  # weak view
        teacher_target = torch.sigmoid(teacher_preds[4])
    student_prob = torch.sigmoid(preds[4])
    consistency_loss = F.mse_loss(student_prob, teacher_target)
    loss_consistency = CONSISTENCY_W * consistency_loss

    M_scribble, scribble_label, M_pseudo = build_tier_masks_gpu(scribble, dilate_radius=ANCHOR_DILATE_RADIUS)
    pseudo_weight = M_pseudo * conf * boundary_density_weight(gts)

    def _anchor(pred):
        return masked_bce_iou(pred, scribble_label, M_scribble)

    def _pseudo(pred):
        return masked_bce_iou(pred, gts, pseudo_weight)

    loss_anchor = (_anchor(preds[0]) * 0.0625 + _anchor(preds[1]) * 0.125 + _anchor(preds[2]) * 0.25 +
                   _anchor(preds[3]) * 0.5 + _anchor(preds[5]) +
                   _anchor(preds[6][0]) * 0.125 + _anchor(preds[6][1]) * 0.125 +
                   _anchor(preds[6][2]) * 0.125 + _anchor(preds[6][3]) * 0.125 + _anchor(preds[4]))
    loss_pseudo = (_pseudo(preds[0]) * 0.0625 + _pseudo(preds[1]) * 0.125 + _pseudo(preds[2]) * 0.25 +
                   _pseudo(preds[3]) * 0.5 + _pseudo(preds[5]) +
                   _pseudo(preds[6][0]) * 0.125 + _pseudo(preds[6][1]) * 0.125 +
                   _pseudo(preds[6][2]) * 0.125 + _pseudo(preds[6][3]) * 0.125 + _pseudo(preds[4]))

    boundary_band = compute_boundary_band(gts, radius=BOUNDARY_BAND_RADIUS)
    loss_boundary = LAMBDA2 * (masked_boundary_loss(preds[0], gts, boundary_band) * 0.0625 +
                               masked_boundary_loss(preds[4], gts, boundary_band))
    loss3 = 2 * ual_loss

    terms = {'anchor': loss_anchor, 'pseudo': LAMBDA1 * loss_pseudo, 'ual': loss3,
             'boundary': loss_boundary, 'consistency': loss_consistency}
    stats = {}
    if arm == 'FT-A':
        # L_rel on the student's (strong-view) stage outputs; targets from weak labels + teacher.
        cache = model.module.decoder.cache
        s4 = scribble.unsqueeze(1) if scribble.dim() == 3 else scribble   # raw undilated (-1/0/1)
        fg, bg = s4 == 1, s4 == 0
        on_scr = fg | bg
        C = conf.float()
        q_T = teacher_target.detach()
        soft = C * gts + (1 - C) * q_T
        y_ref = torch.where(fg, torch.ones_like(soft), torch.where(bg, torch.zeros_like(soft), soft))
        kappa = torch.where(on_scr, torch.ones_like(soft), 1 - u_entropy(y_ref))
        ksum = kappa.sum()
        rel = []
        for k in SRC_STAGES:
            _, p_k, r_k = cache[k]
            r_up = F.interpolate(r_k, size=(TRAINSIZE, TRAINSIZE), mode='bilinear', align_corners=False)
            with torch.no_grad():
                p_up = torch.sigmoid(F.interpolate(p_k.detach(), size=(TRAINSIZE, TRAINSIZE),
                                                   mode='bilinear', align_corners=False))
                t = 1 - (p_up - y_ref).abs()
            l_k = (kappa * F.binary_cross_entropy(r_up, t, reduction='none')).sum() / ksum
            rel.append(l_k)
            stats[f'L_rel_P{k}'] = float(l_k.detach())
            stats[f'share_t_lt_0.5_P{k}'] = (float((kappa * (t < 0.5).float()).sum()), float(ksum))
        terms['L_rel'] = torch.stack(rel).mean()
    return terms, stats


def gammas(model, arm):
    if arm == 'FT0':
        return {}
    return {f'gamma_P{k}': float(model.module.decoder.gamma(k).detach()) for k in SRC_STAGES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['FT0', 'FT-A', 'FT-E'])
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save_path', required=True)
    ap.add_argument('--log_csv', required=True)
    args = ap.parse_args()
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)

    seed_all(0)
    cudnn.benchmark = True   # as Train.py
    device = 'cuda'
    logging.basicConfig(filename=os.path.join(args.save_path, 'log.log'),
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    model, teacher, optimizer = build(args.arm, device)
    loader = make_loader(args.limit)
    total_step = len(loader)
    print(f"[{args.arm}] {total_step} steps/epoch, {args.epochs} epochs, lr exp42={LR} "
          f"groups={[(g['name'], g['lr'], g['weight_decay'], sum(p.numel() for p in g['params'])) for g in optimizer.param_groups]}",
          flush=True)

    term_names = ['anchor', 'pseudo', 'ual', 'boundary', 'consistency'] + (['L_rel'] if args.arm == 'FT-A' else [])
    fields = ['epoch'] + [f'loss_{t}' for t in term_names] + ['loss_total'] + \
             ([f'gamma_P{k}' for k in SRC_STAGES] if args.arm != 'FT0' else []) + \
             ([f'L_rel_P{k}' for k in SRC_STAGES] + [f'share_t_lt_0.5_P{k}' for k in SRC_STAGES]
              if args.arm == 'FT-A' else []) + ['seconds']
    with open(args.log_csv, 'w', newline='') as f:
        csv.writer(f).writerow(fields)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        acc = {t: 0.0 for t in term_names + ['total']}
        rel_acc = {k: 0.0 for k in SRC_STAGES}
        share_acc = {k: [0.0, 0.0] for k in SRC_STAGES}
        n = 0
        for i, batch in enumerate(loader, start=1):
            optimizer.zero_grad()
            terms, stats = compute_losses(model, teacher, batch, args.arm, i, total_step, device)
            loss = sum(terms.values())
            loss.backward()
            clip_gradient(optimizer, CLIP)
            optimizer.step()
            update_teacher(model.module, teacher, EMA_DECAY)
            for t in term_names:
                acc[t] += float(terms[t].detach())
            acc['total'] += float(loss.detach())
            if args.arm == 'FT-A':
                for k in SRC_STAGES:
                    rel_acc[k] += stats[f'L_rel_P{k}']
                    share_acc[k][0] += stats[f'share_t_lt_0.5_P{k}'][0]
                    share_acc[k][1] += stats[f'share_t_lt_0.5_P{k}'][1]
            n += 1
            if i % 100 == 0 or i == total_step or i == 1:
                logging.info(f"[{args.arm}] Epoch [{epoch:03d}/{args.epochs:03d}] Step [{i:04d}/{total_step:04d}] "
                             + ' '.join(f"{t}={float(terms[t].detach()):.4f}" for t in term_names)
                             + f" total={float(loss.detach()):.4f} " + str(gammas(model, args.arm)))
        g = gammas(model, args.arm)
        row = [epoch] + [acc[t] / n for t in term_names] + [acc['total'] / n] + \
              ([g[f'gamma_P{k}'] for k in SRC_STAGES] if args.arm != 'FT0' else []) + \
              ([rel_acc[k] / n for k in SRC_STAGES] + [share_acc[k][0] / share_acc[k][1] for k in SRC_STAGES]
               if args.arm == 'FT-A' else []) + [round(time.time() - t0, 1)]
        with open(args.log_csv, 'a', newline='') as f:
            csv.writer(f).writerow(row)
        print(f"[{args.arm}] epoch {epoch} " + ' '.join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                                                       for k, v in zip(fields[1:], row[1:])), flush=True)

    torch.save(model.state_dict(), os.path.join(args.save_path, f'Net_epoch_{args.epochs}.pth'))
    torch.save(teacher.state_dict(), os.path.join(args.save_path, f'Net_epoch_{args.epochs}_ema.pth'))
    print(f"[{args.arm}] saved {args.save_path}/Net_epoch_{args.epochs}.pth (+ _ema)", flush=True)


if __name__ == '__main__':
    main()
