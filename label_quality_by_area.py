"""label_quality_by_area.py -- scores the OLD (SAM-derived) vs NEW (Exp.18-relabel) training
pseudo-labels against real GT, binned by GT object-area fraction, to check whether Exp.19's
relabeled targets inherited Exp.18's tiny-object blindness (found in the NC4K worst-50
analysis) or whether the relabel process (scribble-constrained fusion) actually helped small
objects specifically. Answers: does relabel v2 need a small-object-specific fix, or did v1
already solve it at the label level?
"""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, "evaluation")
import sod_metrics as M

GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/GT")
OLD_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination")
NEW_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination_relabel_exp18")

BINS = [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01)]
BIN_LABELS = ["tiny (<2%)", "small (2-5%)", "medium (5-10%)", "large (10-20%)", "huge (>20%)"]

names = sorted(os.listdir(GT_DIR))
print(f"Scoring {len(names)} images, old vs new labels, binned by GT area fraction...")

records = []
for name in names:
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    old = cv2.imread(os.path.join(OLD_DIR, name), cv2.IMREAD_GRAYSCALE)
    new = cv2.imread(os.path.join(NEW_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None or old is None or new is None:
        continue
    if old.shape != gt.shape:
        old = cv2.resize(old, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    if new.shape != gt.shape:
        new = cv2.resize(new, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt > 127)
    area_frac = gt_bin.sum() / gt_bin.size

    wfm_old = M.WeightedFmeasure()
    wfm_old.step(pred=old, gt=gt)
    wfm_new = M.WeightedFmeasure()
    wfm_new.step(pred=new, gt=gt)

    mae_old = np.abs(old.astype(np.float32) / 255 - gt_bin.astype(np.float32)).mean()
    mae_new = np.abs(new.astype(np.float32) / 255 - gt_bin.astype(np.float32)).mean()

    records.append({
        "name": name, "area_frac": area_frac,
        "wfm_old": wfm_old.weighted_fms[0], "wfm_new": wfm_new.weighted_fms[0],
        "mae_old": mae_old, "mae_new": mae_new,
    })

print(f"\n{'bin':<18}{'n':>6}{'wFm(old)':>12}{'wFm(new)':>12}{'delta':>10}{'MAE(old)':>11}{'MAE(new)':>11}")
for (lo, hi), label in zip(BINS, BIN_LABELS):
    bucket = [r for r in records if lo <= r["area_frac"] < hi]
    if not bucket:
        print(f"{label:<18}{0:>6}  (empty)")
        continue
    n = len(bucket)
    wfm_old_avg = sum(r["wfm_old"] for r in bucket) / n
    wfm_new_avg = sum(r["wfm_new"] for r in bucket) / n
    mae_old_avg = sum(r["mae_old"] for r in bucket) / n
    mae_new_avg = sum(r["mae_new"] for r in bucket) / n
    delta = wfm_new_avg - wfm_old_avg
    print(f"{label:<18}{n:>6}{wfm_old_avg:>12.4f}{wfm_new_avg:>12.4f}{delta:>+10.4f}{mae_old_avg:>11.4f}{mae_new_avg:>11.4f}")

n = len(records)
wfm_old_all = sum(r["wfm_old"] for r in records) / n
wfm_new_all = sum(r["wfm_new"] for r in records) / n
print(f"\n{'ALL':<18}{n:>6}{wfm_old_all:>12.4f}{wfm_new_all:>12.4f}{wfm_new_all - wfm_old_all:>+10.4f}")
