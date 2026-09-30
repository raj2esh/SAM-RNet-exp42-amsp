#!/usr/bin/env python3
"""
detect_then_zoom_general.py -- same detect-then-zoom procedure validated on NC4K
(NC4K Fbw +0.024), applied to CAMO and COD10K to check whether the technique generalizes or
was NC4K-specific (NC4K's test distribution skews toward larger objects overall per the
area-histogram diagnostic, so the win there doesn't guarantee the same on CAMO/COD10K).
"""
import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True, choices=['CAMO', 'COD10K', 'NC4K'])
opt = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

CKPT = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
IMG_DIR = f"datasets/{opt.dataset}/Test/Imgs"
OUT_DIR = f"results_zoom_valselected/{opt.dataset}"
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]
PAD_FRAC = 0.45  # CAMO-val-selected (zoom_sweep_camo.py: E_loosecrop, wFm 0.8292 vs original 0.8275)
MIN_CROP_FRAC = 0.30  # CAMO-val-selected

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print("Loaded checkpoint:", CKPT, "dataset:", opt.dataset)

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_prob(pil_img_or_crop, out_hw):
    img_t = img_transform(pil_img_or_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()


def find_bbox(prob):
    for t in THRESH_LADDER:
        mask = prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            return ys.min(), ys.max(), xs.min(), xs.max()
    return None


fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"Running detect-then-zoom on {len(fnames)} {opt.dataset} images...")

n_zoomed = 0
n_coarse_only = 0

for i, fname in enumerate(fnames):
    pil_img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
    w, h = pil_img.size

    coarse_prob = infer_prob(pil_img, (h, w))
    final_prob = coarse_prob.copy()

    bbox = find_bbox(coarse_prob)
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        bh, bw = y1 - y0, x1 - x0
        pad_y, pad_x = int(bh * PAD_FRAC) + 1, int(bw * PAD_FRAC) + 1
        y0p, y1p = max(0, y0 - pad_y), min(h, y1 + pad_y)
        x0p, x1p = max(0, x0 - pad_x), min(w, x1 + pad_x)

        min_crop_h, min_crop_w = int(h * MIN_CROP_FRAC), int(w * MIN_CROP_FRAC)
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
            n_zoomed += 1
        else:
            n_coarse_only += 1
    else:
        n_coarse_only += 1

    out = np.clip(final_prob, 0, 1) * 255
    out_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
    cv2.imwrite(os.path.join(OUT_DIR, out_name), out)

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(fnames)} done (zoomed={n_zoomed}, coarse_only={n_coarse_only})")

print(f"\nDone {opt.dataset}. zoomed={n_zoomed}, coarse_only={n_coarse_only}")
