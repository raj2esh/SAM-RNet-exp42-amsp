"""
Phase 0.5 shared code: frozen Exp.42 model, reliability heads, stage capture hooks,
T5-identical metric / flip helpers, paired bootstrap.
"""
import os
import sys
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "eval"))

from custom_arch_pvt import CustomSAMRNetPVT  # noqa: E402
from metrics import Smeasure, WeightedFmeasure, MAE, Fmeasure  # noqa: E402

CKPT = os.path.join(REPO, "snapshots/SAM_RNet_Exp42/Net_epoch_best.pth")
INPUT_SIZE = 448
C_D = 128
STAGES = [4, 3, 2]            # head k reads decoder stage k (d_k, P_k)
GATED_BY = {4: 3, 3: 2, 2: 1}  # head k drives the gate input of decoder stage GATED_BY[k]
EPS_U = 1e-6

# Training data: data_combined/TrainDataset/* in the repo are dangling symlinks to the dead
# .106 server (/usershome/cs671_user13/RJ/...). Same paths re-rooted on this server:
TRAIN_ROOTS = dict(
    image_root="/home/rajesh/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Imgs/",
    gt_root="/home/rajesh/RJ/SAM-RNet-exp13-spanet/data_combined/TrainDataset/AMSP_Data/Mask/",
    scribble_root="/home/rajesh/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Scribble/",
    conf_root="/home/rajesh/RJ/SAM-RNet-exp13-spanet/data_combined/TrainDataset/AMSP_Data/Confidence/",
)


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_frozen_model(device):
    model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
    sd = torch.load(CKPT, map_location=device)
    model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def model_checksum(model):
    s = 0.0
    for v in model.state_dict().values():
        if torch.is_floating_point(v):
            s += float(v.double().abs().sum())
    return s


def u_entropy(p):
    """Normalised binary entropy in [0, 1]; p clamped to [1e-6, 1 - 1e-6]."""
    if isinstance(p, torch.Tensor):
        p = p.clamp(EPS_U, 1 - EPS_U)
        return -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / np.log(2)
    p = np.clip(p, EPS_U, 1 - EPS_U)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)


class ReliabilityHead(nn.Module):
    """depthwise 3x3 on (C_d+2) -> 1x1 to 16 -> ReLU -> 1x1 to 1; final bias 2.2."""

    def __init__(self, c_d=C_D):
        super().__init__()
        c = c_d + 2
        self.dw = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, 16, kernel_size=1)
        self.out = nn.Conv2d(16, 1, kernel_size=1)
        nn.init.constant_(self.out.bias, 2.2)

    def forward(self, d_k, p_logit):
        p = torch.sigmoid(p_logit)
        x = torch.cat([d_k.detach(), p.detach(), u_entropy(p).detach()], dim=1)
        return torch.sigmoid(self.out(F.relu(self.pw(self.dw(x)))))


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = nn.ModuleDict({str(k): ReliabilityHead() for k in STAGES})

    def forward(self, k, d_k, p_logit):
        return self.h[str(k)](d_k, p_logit)


class StageCapture:
    """Forward hooks on decoder.stage{4,3,2}: capture (d_k = fused, P_k = pred) at native res."""

    def __init__(self, model):
        self.out = {}
        self.handles = []
        for k in STAGES:
            stage = getattr(model.decoder, f"stage{k}")
            self.handles.append(stage.register_forward_hook(self._hook(k)))

    def _hook(self, k):
        def hook(module, inp, output):
            fused, pred = output
            self.out[k] = (fused, pred)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


# ---- T5-identical helpers (copied verbatim in behaviour from analysis/phase0/t5_final_pass.py) ----

def compute_metrics(pred, gt):
    pred_uint8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    if pred_uint8.shape != gt.shape:
        pred_uint8 = cv2.resize(pred_uint8, (gt.shape[1], gt.shape[0]))
    sm = Smeasure()
    wfm = WeightedFmeasure()
    mae = MAE()
    sm.step(pred_uint8, gt)
    wfm.step(pred_uint8, gt)
    mae.step(pred_uint8, gt)
    return {'Sm': sm.get_results()['sm'], 'wFm': wfm.get_results()['wfm'], 'MAE': mae.get_results()['mae']}


def f_curve(pred, gt):
    """Plain F-measure curve (256 thresholds, beta^2 = 0.3) from eval/metrics.py Fmeasure,
    same uint8 conversion as compute_metrics."""
    pred_uint8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    if pred_uint8.shape != gt.shape:
        pred_uint8 = cv2.resize(pred_uint8, (gt.shape[1], gt.shape[0]))
    fm = Fmeasure()
    fm.step(pred_uint8, gt)
    return np.asarray(fm.changeable_fms[0], dtype=np.float64)


def compute_flip_stats(base_p1, var_p1, gt):
    h, w = gt.shape
    base_rs = cv2.resize(base_p1, (w, h))
    var_rs = cv2.resize(var_p1, (w, h))
    gt_binary = gt > 128
    base_binary = base_rs >= 0.5
    var_binary = var_rs >= 0.5
    base_wrong = base_binary != gt_binary
    base_right = ~base_wrong
    w2r = base_wrong & (var_binary == gt_binary)
    r2w = base_right & (var_binary != gt_binary)
    n_bw = base_wrong.sum()
    n_br = base_right.sum()
    return (w2r.sum() / (n_bw + 1e-7), r2w.sum() / (n_br + 1e-7),
            (w2r.sum() - r2w.sum()) / (n_bw + 1e-7))


def metric_job(fname, gt, preds, flip_pairs):
    out = {'fname': fname}
    curves = {}
    for v, p in preds.items():
        m = compute_metrics(p, gt)
        for key in ('Sm', 'wFm', 'MAE'):
            out[f'{v}_{key}'] = m[key]
        curves[v] = f_curve(p, gt)
    for v, (a, b) in flip_pairs.items():
        w2r, r2w, net = compute_flip_stats(a, b, gt)
        out[f'{v}_wrong_to_right'] = w2r
        out[f'{v}_right_to_wrong'] = r2w
        out[f'{v}_net_fixed'] = net
    return out, curves


def bootstrap_contrast(values_a, values_b, n_resamples=10000, seed=0):
    """Paired A - B, identical method to analysis/phase0/t7_final.py (np.random.seed(seed),
    np.random.choice(n, n) per resample; reseeding => same indices for every metric)."""
    np.random.seed(seed)
    d = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    n = len(d)
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = np.random.choice(n, size=n, replace=True)
        boots[i] = d[idx].mean()
    lo, hi = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
    return d.mean(), lo, hi, ("yes" if (lo > 0 or hi < 0) else "no")
