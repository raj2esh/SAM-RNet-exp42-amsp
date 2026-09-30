"""label_quality_by_area_v2.py -- three-way comparison: SAM (old) vs relabel v1
(Exp.18-plain-derived) vs relabel v2 (Exp.18-zoom-refined-derived) training pseudo-labels
against real GT, binned by GT area fraction. Confirms whether v2 fixes v1's tiny-object
regression (wFm -0.013 vs SAM) while keeping the gains on every other bin.
"""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, "evaluation")
import sod_metrics as M

GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/GT")
OLD_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination")
V1_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination_relabel_exp18")
V2_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/Combination_relabel_exp18_v2")

BINS = [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01)]
BIN_LABELS = ["tiny (<2%)", "small (2-5%)", "medium (5-10%)", "large (10-20%)", "huge (>20%)"]

names = sorted(os.listdir(GT_DIR))
print(f"Scoring {len(names)} images: SAM vs relabel-v1 vs relabel-v2, binned by GT area...")

records = []
for name in names:
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    old = cv2.imread(os.path.join(OLD_DIR, name), cv2.IMREAD_GRAYSCALE)
    v1 = cv2.imread(os.path.join(V1_DIR, name), cv2.IMREAD_GRAYSCALE)
    v2 = cv2.imread(os.path.join(V2_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None or old is None or v1 is None or v2 is None:
        continue
    for arr_name in ["old", "v1", "v2"]:
        arr = locals()[arr_name]
        if arr.shape != gt.shape:
            locals()[arr_name] = cv2.resize(arr, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt > 127)
    area_frac = gt_bin.sum() / gt_bin.size

    wfm_old = M.WeightedFmeasure()
    wfm_old.step(pred=old, gt=gt)
    wfm_v1 = M.WeightedFmeasure()
    wfm_v1.step(pred=v1, gt=gt)
    wfm_v2 = M.WeightedFmeasure()
    wfm_v2.step(pred=v2, gt=gt)

    records.append({
        "name": name, "area_frac": area_frac,
        "wfm_old": wfm_old.weighted_fms[0],
        "wfm_v1": wfm_v1.weighted_fms[0],
        "wfm_v2": wfm_v2.weighted_fms[0],
    })

print(f"\n{'bin':<18}{'n':>6}{'SAM':>10}{'v1':>10}{'v2':>10}{'v1-SAM':>10}{'v2-SAM':>10}{'v2-v1':>10}")
for (lo, hi), label in zip(BINS, BIN_LABELS):
    bucket = [r for r in records if lo <= r["area_frac"] < hi]
    if not bucket:
        continue
    n = len(bucket)
    old_avg = sum(r["wfm_old"] for r in bucket) / n
    v1_avg = sum(r["wfm_v1"] for r in bucket) / n
    v2_avg = sum(r["wfm_v2"] for r in bucket) / n
    print(f"{label:<18}{n:>6}{old_avg:>10.4f}{v1_avg:>10.4f}{v2_avg:>10.4f}"
          f"{v1_avg - old_avg:>+10.4f}{v2_avg - old_avg:>+10.4f}{v2_avg - v1_avg:>+10.4f}")

n = len(records)
old_all = sum(r["wfm_old"] for r in records) / n
v1_all = sum(r["wfm_v1"] for r in records) / n
v2_all = sum(r["wfm_v2"] for r in records) / n
print(f"\n{'ALL':<18}{n:>6}{old_all:>10.4f}{v1_all:>10.4f}{v2_all:>10.4f}"
      f"{v1_all - old_all:>+10.4f}{v2_all - old_all:>+10.4f}{v2_all - v1_all:>+10.4f}")
