"""
Phase 0.5 Steps 3 + 4 on one test set. Test GT is used only for measurement (and for the
G_oracle / G_soften_oracle reruns, which are GT oracles by definition, as in Phase 0 T5).

Per image, 4 forward passes of the frozen Exp.42 model (448, output index 4, no zoom/floor):
  base            -- hooks inactive; also yields P_k, d_k, r_k for Step 3 and soften_probe
  G_probe         -- decoder stage GATED_BY[k] gate input := 0 (gate 0.5) where r_k < 0.5,
                     r_k recomputed online from this pass's own stage-k output
  G_probe_random  -- same pixel count per stage as G_probe, uniformly random (seed 0)
  G_oracle        -- T5 G_oracle, identical mask rule (rerun for max F / mean F)
No-network-edit variants: soften_probe, G_soften_oracle (T5 rule).

Usage: python p05_eval.py --dataset CAMO --heads results/phase05/heads.pth --out results/phase05 [--limit 100]
"""
import os
import csv
import time
import argparse
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from torchvision import transforms
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import roc_auc_score, average_precision_score

from p05_common import (REPO, STAGES, GATED_BY, INPUT_SIZE, seed_all, load_frozen_model,
                        u_entropy, Heads, metric_job)

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True)
ap.add_argument('--heads', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--workers', type=int, default=8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
pool = Pool(args.workers)  # created before CUDA init; workers only run numpy metric code

seed_all(0)
device = 'cuda'
model = load_frozen_model(device)
heads = Heads().to(device)
heads.load_state_dict(torch.load(args.heads, map_location=device), strict=True)
heads.eval()

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Harness:
    """Forward hooks on decoder stages 4,3,2 (capture d_k, P_k, online r_k) and forward
    pre-hooks on stages 3,2,1 (T5-style gate edit: prev_pred := 0 at masked pixels)."""

    def __init__(self, model):
        self.mode = 'base'
        self.cur = {}          # k -> (d_k, P_k, r_k) of the current pass
        self.masks = {}        # k -> bool mask (gate res) applied in the current pass
        self.random_counts = {}
        self.rng = np.random.RandomState(0)
        self.gt = None
        self.oracle_shares = []
        for k in STAGES:
            getattr(model.decoder, f'stage{k}').register_forward_hook(self._fwd(k))
        for k in STAGES:
            getattr(model.decoder, f'stage{GATED_BY[k]}').register_forward_pre_hook(self._pre(k))

    def _fwd(self, k):
        def hook(module, inp, output):
            fused, pred = output
            with torch.no_grad():
                r = heads(k, fused, pred)
            self.cur[k] = (fused, pred, r)
        return hook

    def _pre(self, k):
        def hook(module, inp):
            feat_hat, prev_pred = inp
            if self.mode == 'base':
                return None
            H, W = prev_pred.shape[-2:]
            if self.mode == 'G_probe':
                r_up = F.interpolate(self.cur[k][2], size=(H, W), mode='bilinear', align_corners=False)
                m = (r_up < 0.5)
            elif self.mode == 'G_probe_random':
                n = self.random_counts[k]
                flat = np.zeros(H * W, dtype=bool)
                if n > 0:
                    flat[self.rng.choice(H * W, size=n, replace=False)] = True
                m = torch.from_numpy(flat.reshape(1, 1, H, W)).to(prev_pred.device)
            elif self.mode == 'G_oracle':
                # identical to analysis/phase0/t5_final_pass.py G_oracle
                prev_np = torch.sigmoid(prev_pred).squeeze().cpu().numpy()
                pred_binary = prev_np >= 0.5
                gt_ds = cv2.resize(self.gt.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
                oracle = pred_binary != (gt_ds > 128)
                self.oracle_shares.append(oracle.sum() / oracle.size)
                m = torch.tensor(oracle, dtype=torch.bool, device=prev_pred.device)[None, None]
            else:
                raise ValueError(self.mode)
            self.masks[k] = m
            out = prev_pred.clone()
            out[m.expand_as(out)] = 0
            return (feat_hat, out)
        return hook

    def run(self, img_t, mode):
        self.mode = mode
        self.cur, self.masks = {}, {}
        with torch.no_grad():
            res = model(img_t)
        self.mode = 'base'
        return torch.sigmoid(res[4]).squeeze().cpu().numpy()


H = Harness(model)


def neg_contour_distance(p):
    b = p > 0.5
    if b.all() or (~b).all():
        return np.full(p.shape, -float(p.shape[0] * p.shape[1]), dtype=np.float32)
    d = np.where(b, distance_transform_edt(b), distance_transform_edt(~b))
    return (-d).astype(np.float32)


img_dir = os.path.join(REPO, f'datasets/{args.dataset}/Test/Imgs')
gt_dir = os.path.join(REPO, f'datasets/{args.dataset}/Test/GT')
fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
if args.limit:
    fnames = fnames[:args.limit]

det = {k: {'wrong': [], 'probe': [], 'entropy': [], 'contour': [], 'conf': []} for k in STAGES}
extra_rows = {}
jobs = []
rows, curves = [], {}


def collect(job):
    out, c = job.get()
    out.update(extra_rows.pop(out['fname']))
    rows.append(out)
    for v, cv in c.items():
        curves.setdefault(v, []).append(cv)

t0 = time.time()
for idx, fname in enumerate(fnames):
    gt = cv2.imread(os.path.join(gt_dir, fname.replace('.jpg', '.png').replace('.jpeg', '.png')),
                    cv2.IMREAD_GRAYSCALE)
    pil = Image.open(os.path.join(img_dir, fname)).convert('RGB')
    w0, h0 = pil.size
    img_t = img_transform(pil).unsqueeze(0).to(device)
    H.gt = gt
    row = {}

    # --- base ---
    base_p1 = H.run(img_t, 'base')
    base_cur = {k: (H.cur[k][1], H.cur[k][2]) for k in STAGES}

    # Step 3: detection at P_k native resolution
    for k in STAGES:
        p = torch.sigmoid(base_cur[k][0]).squeeze().cpu().numpy().astype(np.float32)
        r = base_cur[k][1].squeeze().cpu().numpy().astype(np.float32)
        hk, wk = p.shape
        gt_k = cv2.resize(gt.astype(np.float32) / 255.0, (wk, hk), interpolation=cv2.INTER_AREA) > 0.5
        wrong = (p > 0.5) != gt_k
        d = det[k]
        d['wrong'].append(wrong.ravel())
        d['probe'].append((1 - r).ravel())
        d['entropy'].append(u_entropy(p).astype(np.float32).ravel())
        d['contour'].append(neg_contour_distance(p).ravel())
        d['conf'].append((np.abs(p - 0.5) > 0.4).ravel())

    # soften_probe: union over stages of (r_k < 0.5) at native res, nearest-upsampled to GT size
    union = np.zeros(gt.shape, dtype=bool)
    for k in STAGES:
        mk = (base_cur[k][1].squeeze().cpu().numpy() < 0.5).astype(np.uint8)
        union |= cv2.resize(mk, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    base_pred = cv2.resize(base_p1, (w0, h0))
    soften_pred = base_pred.copy()
    soften_pred[union] = 0.5
    row['soften_probe_mask_share'] = union.mean()

    # --- G_probe ---
    gp_p1 = H.run(img_t, 'G_probe')
    counts = {}
    for k in STAGES:
        m = H.masks[k]
        counts[k] = int(m.sum())
        row[f'G_probe_mask_share_P{k}'] = counts[k] / m.numel()
    row['G_probe_mask_share'] = np.mean([row[f'G_probe_mask_share_P{k}'] for k in STAGES])

    # --- G_probe_random (same counts per stage) ---
    H.random_counts = counts
    gr_p1 = H.run(img_t, 'G_probe_random')
    for k in STAGES:
        assert int(H.masks[k].sum()) == counts[k]
        row[f'G_probe_random_mask_share_P{k}'] = counts[k] / H.masks[k].numel()

    # --- G_oracle (T5 rerun) + G_soften_oracle (T5 rule) ---
    H.oracle_shares = []
    go_p1 = H.run(img_t, 'G_oracle')
    row['G_oracle_mask_share'] = np.mean(H.oracle_shares)
    base_binary = cv2.resize(base_p1, (gt.shape[1], gt.shape[0])) >= 0.5
    gso_pred = base_pred.copy()
    gso_pred[base_binary != (gt > 128)] = 0.5

    extra_rows[fname] = row
    preds = {
        'base': base_pred,
        'G_probe': cv2.resize(gp_p1, (w0, h0)),
        'G_probe_random': cv2.resize(gr_p1, (w0, h0)),
        'soften_probe': soften_pred,
        'G_oracle': cv2.resize(go_p1, (w0, h0)),
        'G_soften_oracle': gso_pred,
    }
    flips = {'G_probe': (base_p1, gp_p1), 'G_probe_random': (base_p1, gr_p1)}
    jobs.append(pool.apply_async(metric_job, (fname, gt, preds, flips)))
    while len(jobs) > 4 * args.workers:  # backpressure: bound queued prediction maps
        collect(jobs.pop(0))

    if (idx + 1) % 250 == 0:
        print(f"  [{args.dataset}] {idx + 1}/{len(fnames)} forwards done ({time.time() - t0:.0f}s)", flush=True)

pool.close()
for j in jobs:
    collect(j)
pool.join()
print(f"  [{args.dataset}] metrics done ({time.time() - t0:.0f}s)", flush=True)

# per-image CSV
per_img = os.path.join(args.out, f'gating_per_image_{args.dataset}.csv')
keys = list(rows[0].keys())
with open(per_img, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['dataset'] + keys)
    w.writeheader()
    for r in rows:
        w.writerow({'dataset': args.dataset, **r})
np.savez(os.path.join(args.out, f'fcurves_{args.dataset}.npz'),
         fnames=np.array([r['fname'] for r in rows]), **{v: np.stack(c) for v, c in curves.items()})

# Step 3 detection metrics
det_path = os.path.join(args.out, f'detection_{args.dataset}.csv')
with open(det_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['dataset', 'stage', 'score', 'n_pixels', 'n_wrong', 'AUROC', 'AP',
                'n_conf', 'n_wrong_conf', 'AUROC_conf', 'AP_conf', 'share_wrong_confident'])
    for k in STAGES:
        d = {key: np.concatenate(v) for key, v in det[k].items()}
        y, c = d['wrong'], d['conf']
        for name, sk in [('Reliability(1-r)', 'probe'), ('Entropy', 'entropy'), ('NegContourDist', 'contour')]:
            s = d[sk]

            def auc_ap(yy, ss):
                if yy.min() == yy.max():
                    return float('nan'), float('nan')
                return roc_auc_score(yy, ss), average_precision_score(yy, ss)
            auc, apv = auc_ap(y, s)
            auc_c, ap_c = auc_ap(y[c], s[c])
            w.writerow([args.dataset, f'P{k}', name, y.size, int(y.sum()), auc, apv,
                        int(c.sum()), int(y[c].sum()), auc_c, ap_c, y[c].sum() / max(y.sum(), 1)])
print(f"  [{args.dataset}] wrote {per_img}, {det_path} ({time.time() - t0:.0f}s)", flush=True)
