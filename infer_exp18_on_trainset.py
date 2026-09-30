#!/usr/bin/env python3
"""
infer_exp18_on_trainset.py -- runs Exp.18's checkpoint (PVTv2-b3 @ 448res, best result of the
whole investigation) on the 4,038 TRAINING images at its native 448 resolution, saving
predictions to results_trainset_exp18/. Same pattern as infer_exp16_on_trainset.py, using
the stronger of the two available teachers now that Exp.18 beats Exp.16 on every real
test-set metric.

Purpose: confirm Exp.18 also exceeds the SAM pseudo-label ceiling (Exp.16 already does,
wFmeasure 0.845 vs 0.831) before using it as the label source for round-2 relabel-and-retrain.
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

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
ckpt = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
sd = torch.load(ckpt, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print("Loaded checkpoint:", ckpt)

IMG_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Imgs")
OUT_DIR = "results_trainset_exp18"
os.makedirs(OUT_DIR, exist_ok=True)

img_transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"Running Exp.18 inference on {len(fnames)} training images at 448 res...")

with torch.no_grad():
    for i, fname in enumerate(fnames):
        stem = os.path.splitext(fname)[0]
        pil_img = Image.open(f"{IMG_DIR}/{fname}").convert("RGB")
        w, h = pil_img.size
        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        result = model(img_t)
        res = F.interpolate(result[4], size=(h, w), mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        cv2.imwrite(f"{OUT_DIR}/{stem}.png", res * 255)

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(fnames)} done")

print("Inference complete.")
