#!/usr/bin/env python3
"""
build_relabel_exp18.py -- round-2 relabel-and-retrain, Part A: fuse Exp.18's own trainset
predictions with the scribble as a hard constraint, producing a new Combination_relabel/
pseudo-label set to replace the original SAM-derived one.

Rule (never flip a pixel the scribble directly contradicts): wherever the scribble marks a
pixel fg(1) or bg(2), the relabeled pseudo-label is forced to match the scribble exactly;
everywhere else (scribble==0, unlabeled -- confirmed via check_scribble_encoding.py: raw
files are 0=unlabeled/1=fg/2=bg), use Exp.18's own prediction, thresholded at 128 to match
the existing Combination/ format (confirmed already hard-binary 0/255, not continuous).

This is explicitly NOT a repeat of Exp.3's failure mode (Exp.3 let an already-overfitting
model regenerate its own labels mid-training, a feedback loop reinforcing its own mistakes)
-- this is a frozen, independently-validated, much stronger teacher (Exp.18, fully trained
and evaluated, beats the SAM pseudo-label ceiling on wFmeasure) relabeling once, offline,
before a *fresh* student's training run begins.
"""
import os
import cv2
import numpy as np
from tqdm import tqdm

SCRIBBLE_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Scribble")
PRED_DIR = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/results_trainset_exp18")
OUT_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination_relabel_exp18")
os.makedirs(OUT_DIR, exist_ok=True)

names = sorted(os.listdir(SCRIBBLE_DIR))
n_fg_forced = n_bg_forced = n_pred_used = 0
n_written = 0

for name in tqdm(names):
    scribble_path = os.path.join(SCRIBBLE_DIR, name)
    pred_path = os.path.join(PRED_DIR, name)
    if not os.path.exists(pred_path):
        print(f"  WARNING: no prediction for {name}, skipping")
        continue

    scribble = cv2.imread(scribble_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if scribble.shape != pred.shape:
        pred = cv2.resize(pred, (scribble.shape[1], scribble.shape[0]), interpolation=cv2.INTER_NEAREST)

    pred_bin = (pred >= 128).astype(np.uint8) * 255

    relabel = pred_bin.copy()
    fg_mask = scribble == 1
    bg_mask = scribble == 2
    relabel[fg_mask] = 255
    relabel[bg_mask] = 0

    n_fg_forced += int(fg_mask.sum())
    n_bg_forced += int(bg_mask.sum())
    n_pred_used += int((scribble == 0).sum())

    cv2.imwrite(os.path.join(OUT_DIR, name), relabel)
    n_written += 1

total_px = n_fg_forced + n_bg_forced + n_pred_used
print(f"\nWrote {n_written}/{len(names)} relabeled pseudo-labels -> {OUT_DIR}")
print(f"Pixel breakdown: fg-forced={n_fg_forced} ({100*n_fg_forced/total_px:.2f}%), "
      f"bg-forced={n_bg_forced} ({100*n_bg_forced/total_px:.2f}%), "
      f"model-predicted={n_pred_used} ({100*n_pred_used/total_px:.2f}%)")
