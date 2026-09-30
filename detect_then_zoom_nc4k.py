#!/usr/bin/env python3
"""
detect_then_zoom_nc4k.py -- test-time detect-then-zoom refinement on Exp.18's checkpoint,
targeting the worst-50 finding: NC4K failures are tiny objects (~11x smaller than average)
missed outright, not large-object boundary loss or fine structure. Downsampling the whole
image to 448 gives a small object too few pixels to be detected; this instead does a coarse
pass to locate where the object roughly is, then crops+zooms into that region and re-infers
at the SAME 448 resolution but now covering only the object's neighborhood -- multiplying
its effective pixel budget by (image_area / crop_area).

Two passes per image:
  1. Coarse: resize full image to 448, forward, sigmoid -> RAW probability map (NOT
     min-max-renormalized like Test_exp16.py's saved predictions -- that renormalization is
     itself suspected to hurt tiny objects, since it stretches whatever weak/noisy variation
     exists to fill the full 0-255 range, potentially amplifying noise over true signal).
  2. Zoom: threshold the coarse probability with a ladder (0.3 -> 0.15 -> 0.05, whichever
     first yields a non-empty region) to locate a candidate bounding box, pad it generously
     (30% each side, minimum crop = 20% of the image's shorter side, clipped to image
     bounds), crop the ORIGINAL image to that box, resize the crop to 448, forward again.

Fusion: full-image canvas initialized from the coarse probability map; the zoomed
prediction (resized back to the crop's original pixel footprint) is pasted into the crop
region, replacing the coarse estimate there. If no region clears even the lowest threshold,
the image is left as coarse-only (no zoom attempted) -- these are the images most worth
checking if the technique fails to help.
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

device = "cuda" if torch.cuda.is_available() else "cpu"

CKPT = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
IMG_DIR = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/datasets/NC4K/Test/Imgs")
OUT_DIR = "results_zoom/NC4K"
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]
PAD_FRAC = 0.30
MIN_CROP_FRAC = 0.20

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print("Loaded checkpoint:", CKPT)

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_prob(pil_img_or_crop, out_hw):
    """Run the model on a PIL image, return sigmoid probability at out_hw (h, w), raw (no renorm)."""
    img_t = img_transform(pil_img_or_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()


def find_bbox(prob, h, w):
    for t in THRESH_LADDER:
        mask = prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            return y0, y1, x0, x1, t
    return None


fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"Running detect-then-zoom on {len(fnames)} NC4K images...")

n_zoomed = 0
n_coarse_only = 0

for i, fname in enumerate(fnames):
    stem = os.path.splitext(fname)[0]
    pil_img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
    w, h = pil_img.size

    coarse_prob = infer_prob(pil_img, (h, w))
    final_prob = coarse_prob.copy()

    bbox = find_bbox(coarse_prob, h, w)
    if bbox is not None:
        y0, y1, x0, x1, used_t = bbox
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
    cv2.imwrite(os.path.join(OUT_DIR, fname.replace('.jpg', '.png').replace('.jpeg', '.png')), out)

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(fnames)} done (zoomed={n_zoomed}, coarse_only={n_coarse_only})")

print(f"\nDone. zoomed={n_zoomed}, coarse_only={n_coarse_only} (no region cleared even t={THRESH_LADDER[-1]})")
