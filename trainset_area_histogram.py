"""trainset_area_histogram.py -- histogram of GT foreground-area-fraction across the 4038
training images, to decide whether zoom-out/scale augmentation is needed at all -- i.e. are
small objects underrepresented in the TRAINING distribution too (would mean the model rarely
sees small-object examples to learn from), or is training-set area roughly balanced while
NC4K's test distribution simply skews smaller (would mean it's a distribution-shift problem,
not a training-data-imbalance problem)?
"""
import os
import cv2
import numpy as np

GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/GT")
NC4K_GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/datasets/NC4K/Test/GT")

BINS = [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01)]
BIN_LABELS = ["tiny (<2%)", "small (2-5%)", "medium (5-10%)", "large (10-20%)", "huge (>20%)"]


def area_fracs(gt_dir):
    fracs = []
    for name in sorted(os.listdir(gt_dir)):
        gt = cv2.imread(os.path.join(gt_dir, name), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        gt_bin = gt > 127
        fracs.append(gt_bin.sum() / gt_bin.size)
    return np.array(fracs)


train_fracs = area_fracs(GT_DIR)
nc4k_fracs = area_fracs(NC4K_GT_DIR)

print(f"Train set: n={len(train_fracs)}, median area_frac={np.median(train_fracs):.4f}, "
      f"mean={train_fracs.mean():.4f}")
print(f"NC4K test: n={len(nc4k_fracs)}, median area_frac={np.median(nc4k_fracs):.4f}, "
      f"mean={nc4k_fracs.mean():.4f}")

print(f"\n{'bin':<18}{'train n':>10}{'train %':>10}{'NC4K n':>10}{'NC4K %':>10}")
for (lo, hi), label in zip(BINS, BIN_LABELS):
    tr_n = ((train_fracs >= lo) & (train_fracs < hi)).sum()
    nc_n = ((nc4k_fracs >= lo) & (nc4k_fracs < hi)).sum()
    print(f"{label:<18}{tr_n:>10}{100*tr_n/len(train_fracs):>9.1f}%{nc_n:>10}{100*nc_n/len(nc4k_fracs):>9.1f}%")
