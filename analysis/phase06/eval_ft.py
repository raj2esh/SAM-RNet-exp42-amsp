"""
Phase 0.6 evaluation of one checkpoint on one test set: base inference (448, output index 4,
no zoom, no floor). Per image: Sm, wFm, MAE, Em (+ plain F curve), T4-style EPR / EIR of P4, P3, P2
relative to P1. FT-A: Phase 0.5 Step 3 detection table with the fine-tuned heads and network.

  python eval_ft.py --arm FT-A --ckpt snapshots/phase06/FT-A/Net_epoch_40.pth --tag FT-A --dataset CAMO --out results/phase06
  python eval_ft.py --arm Exp42 --tag Exp42 ...   (reference: the unmodified start checkpoint)
"""
import os
import csv
import time
import argparse
from multiprocessing import Pool

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['Exp42', 'FT0', 'FT-A', 'FT-E'])
ap.add_argument('--ckpt', default='')
ap.add_argument('--tag', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--workers', type=int, default=8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

from ft_common import metric_job  # noqa: E402
pool = Pool(args.workers)  # before CUDA init

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score  # noqa: E402

from trust_decoder import REPO, build_model, SRC_STAGES, u_entropy  # noqa: E402

device = 'cuda'
torch.manual_seed(0)
if args.arm == 'Exp42':
    model = build_model('FT0')
else:
    model = build_model(args.arm, load_exp42=False, load_heads=False)
    sd = torch.load(os.path.join(REPO, args.ckpt), map_location='cpu')
    model.load_state_dict({k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()},
                          strict=True)
model = model.to(device).eval()

tf = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
img_dir = os.path.join(REPO, f'datasets/{args.dataset}/Test/Imgs')
gt_dir = os.path.join(REPO, f'datasets/{args.dataset}/Test/GT')
fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
if args.limit:
    fnames = fnames[:args.limit]

detect = args.arm == 'FT-A'
det = {k: {'wrong': [], 'probe': [], 'entropy': [], 'contour': [], 'conf': []} for k in SRC_STAGES}


def neg_contour_distance(p):
    b = p > 0.5
    if b.all() or (~b).all():
        return np.full(p.shape, -float(p.shape[0] * p.shape[1]), dtype=np.float32)
    return (-np.where(b, distance_transform_edt(b), distance_transform_edt(~b))).astype(np.float32)


rows, curves, jobs = [], [], []


def collect(j):
    out, c = j.get()
    rows.append(out)
    curves.append(c)


t0 = time.time()
for idx, fn in enumerate(fnames):
    gt = cv2.imread(os.path.join(gt_dir, fn.replace('.jpg', '.png').replace('.jpeg', '.png')), cv2.IMREAD_GRAYSCALE)
    pil = Image.open(os.path.join(img_dir, fn)).convert('RGB')
    w0, h0 = pil.size
    with torch.no_grad():
        res = model(tf(pil).unsqueeze(0).to(device))
    p1 = torch.sigmoid(res[4]).squeeze().cpu().numpy()
    stage_probs = {f'P{k}': torch.sigmoid(res[j]).squeeze().cpu().numpy() for k, j in [(4, 1), (3, 2), (2, 3)]}
    if detect:
        cache = model.decoder.cache
        for k in SRC_STAGES:
            _, p_k, r_k = cache[k]
            p = torch.sigmoid(p_k).squeeze().cpu().numpy().astype(np.float32)
            r = r_k.squeeze().cpu().numpy().astype(np.float32)
            hk, wk = p.shape
            gt_k = cv2.resize(gt.astype(np.float32) / 255.0, (wk, hk), interpolation=cv2.INTER_AREA) > 0.5
            d = det[k]
            d['wrong'].append(((p > 0.5) != gt_k).ravel())
            d['probe'].append((1 - r).ravel())
            d['entropy'].append(u_entropy(p).astype(np.float32).ravel())
            d['contour'].append(neg_contour_distance(p).ravel())
            d['conf'].append((np.abs(p - 0.5) > 0.4).ravel())
    jobs.append(pool.apply_async(metric_job, (fn, gt, cv2.resize(p1, (w0, h0)), stage_probs, p1)))
    while len(jobs) > 4 * args.workers:
        collect(jobs.pop(0))
    if (idx + 1) % 500 == 0:
        print(f"  [{args.tag} {args.dataset}] {idx + 1}/{len(fnames)} ({time.time() - t0:.0f}s)", flush=True)
pool.close()
for j in jobs:
    collect(j)
pool.join()

with open(os.path.join(args.out, f'per_image_{args.tag}_{args.dataset}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['dataset'] + list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({'dataset': args.dataset, **r})
np.savez(os.path.join(args.out, f'fcurve_{args.tag}_{args.dataset}.npz'),
         fnames=np.array([r['fname'] for r in rows]), curves=np.stack(curves))

if detect:
    with open(os.path.join(args.out, f'detection_{args.tag}_{args.dataset}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'stage', 'score', 'n_pixels', 'n_wrong', 'AUROC', 'AP',
                    'n_conf', 'n_wrong_conf', 'AUROC_conf', 'AP_conf', 'share_wrong_confident'])
        for k in SRC_STAGES:
            d = {key: np.concatenate(v) for key, v in det[k].items()}
            y, c = d['wrong'], d['conf']

            def auc_ap(yy, ss):
                if yy.min() == yy.max():
                    return float('nan'), float('nan')
                return roc_auc_score(yy, ss), average_precision_score(yy, ss)
            for name, sk in [('Reliability(1-r)', 'probe'), ('Entropy', 'entropy'), ('NegContourDist', 'contour')]:
                a, p = auc_ap(y, d[sk])
                ac, pc = auc_ap(y[c], d[sk][c])
                w.writerow([args.dataset, f'P{k}', name, y.size, int(y.sum()), a, p,
                            int(c.sum()), int(y[c].sum()), ac, pc, y[c].sum() / max(y.sum(), 1)])
print(f"  [{args.tag} {args.dataset}] done ({time.time() - t0:.0f}s)", flush=True)
