#!/usr/bin/env python3
"""
zoom_sweep_camo.py -- selects detect-then-zoom's threshold-ladder/padding/min-crop
parameters on CAMO ONLY (the val-role split in this codebase's own convention -- Train.py's
--val_root defaults to CAMO-Test, used for bestMAE checkpoint selection throughout this
investigation), freezes the winner, and reports it so COD10K/NC4K can be re-run with a
val-selected setting instead of the original a-priori engineering-judgment defaults.
COD10K and NC4K are NOT touched by this script -- selection happens on CAMO alone.
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT
sys.path.insert(0, "evaluation")
import sod_metrics as M

device = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
IMG_DIR = "datasets/CAMO/Test/Imgs"
GT_DIR = "datasets/CAMO/Test/GT"
INPUT_SIZE = 448

CONFIGS = {
    "A_original":  {"ladder": [0.30, 0.15, 0.05], "pad": 0.30, "min_crop": 0.20},
    "B_stricter":  {"ladder": [0.50, 0.30, 0.10], "pad": 0.30, "min_crop": 0.20},
    "C_looser":    {"ladder": [0.20, 0.10, 0.03], "pad": 0.30, "min_crop": 0.20},
    "D_tightcrop": {"ladder": [0.30, 0.15, 0.05], "pad": 0.15, "min_crop": 0.10},
    "E_loosecrop": {"ladder": [0.30, 0.15, 0.05], "pad": 0.45, "min_crop": 0.30},
}

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_prob(pil_img, out_hw):
    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()


def find_bbox(prob, ladder):
    for t in ladder:
        mask = prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            return ys.min(), ys.max(), xs.min(), xs.max()
    return None


fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))

# cache coarse pass once (identical across all configs -- only the zoom decision differs)
print("Running coarse pass once (shared across all configs)...")
coarse_cache = {}
for fname in fnames:
    pil_img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
    w, h = pil_img.size
    coarse_cache[fname] = (infer_prob(pil_img, (h, w)), w, h, pil_img)
print("Coarse pass done.")

results = {}
for cfg_name, cfg in CONFIGS.items():
    ladder, pad_frac, min_crop_frac = cfg["ladder"], cfg["pad"], cfg["min_crop"]
    WFM = M.WeightedFmeasure()
    SM = M.Smeasure()
    MAE = M.MAE()

    for fname in fnames:
        coarse_prob, w, h, pil_img = coarse_cache[fname]
        final_prob = coarse_prob.copy()
        bbox = find_bbox(coarse_prob, ladder)
        if bbox is not None:
            y0, y1, x0, x1 = bbox
            bh, bw = y1 - y0, x1 - x0
            pad_y, pad_x = int(bh * pad_frac) + 1, int(bw * pad_frac) + 1
            y0p, y1p = max(0, y0 - pad_y), min(h, y1 + pad_y)
            x0p, x1p = max(0, x0 - pad_x), min(w, x1 + pad_x)
            min_crop_h, min_crop_w = int(h * min_crop_frac), int(w * min_crop_frac)
            if (y1p - y0p) < min_crop_h:
                cy = (y0p + y1p) // 2
                y0p, y1p = max(0, cy - min_crop_h // 2), min(h, cy + min_crop_h // 2)
            if (x1p - x0p) < min_crop_w:
                cx = (x0p + x1p) // 2
                x0p, x1p = max(0, cx - min_crop_w // 2), min(w, cx + min_crop_w // 2)
            if y1p > y0p and x1p > x0p:
                crop = pil_img.crop((x0p, y0p, x1p, y1p))
                zoom_prob = infer_prob(crop, (y1p - y0p, x1p - x0p))
                final_prob[y0p:y1p, x0p:x1p] = zoom_prob

        pred = (np.clip(final_prob, 0, 1) * 255).astype(np.uint8)
        gt = cv2.imread(os.path.join(GT_DIR, fname.replace('.jpg', '.png')), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            gt = cv2.imread(os.path.join(GT_DIR, fname), cv2.IMREAD_GRAYSCALE)
        WFM.step(pred=pred, gt=gt)
        SM.step(pred=pred, gt=gt)
        MAE.step(pred=pred, gt=gt)

    wfm = WFM.get_results()['wfm']
    sm = SM.get_results()['sm']
    mae = MAE.get_results()['mae']
    results[cfg_name] = (sm, mae, wfm)
    print(f"{cfg_name}: ladder={ladder} pad={pad_frac} min_crop={min_crop_frac} "
          f"-> Sm={sm:.4f} MAE={mae:.4f} wFm={wfm:.4f}")

best = max(results, key=lambda k: results[k][2])
print(f"\nBest on CAMO (val): {best} with wFm={results[best][2]:.4f}")
print(f"Config: {CONFIGS[best]}")
