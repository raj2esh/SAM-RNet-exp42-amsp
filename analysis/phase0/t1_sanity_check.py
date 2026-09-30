"""
T1 — Sanity check and inference variants.
Run the existing detect_then_zoom_exp42.py pipeline unchanged and measure variants:
(a) base inference only
(b) floor 0.08 only (no zoom)
(c) zoom only (no floor)
(d) zoom + floor (reported configuration)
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
import csv
from pathlib import Path

# Add repo root to path
repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "eval"))

from custom_arch_pvt import CustomSAMRNetPVT
from metrics import Fmeasure, WeightedFmeasure, Smeasure, Emeasure, MAE

# ============================================================================
# Configuration
# ============================================================================

CKPT = "snapshots/SAM_RNet_Exp42/Net_epoch_best.pth"
INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]
PAD_FRAC = 0.45
MIN_CROP_FRAC = 0.30
FLOOR = 0.08

# Reported values for sanity check (with zoom + floor)
REPORTED_METRICS = {
    'CAMO': {'Sm': 0.8674, 'MAE': 0.0487, 'Em': 0.9202, 'wFm': 0.8267},
    'COD10K': {'Sm': 0.8669, 'MAE': 0.0247, 'Em': 0.9243, 'wFm': 0.7999},
    'NC4K': {'Sm': 0.8769, 'MAE': 0.0367, 'Em': 0.9229, 'wFm': 0.8326},
}

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print(f"Loaded checkpoint: {CKPT}")

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ============================================================================
# Helper Functions
# ============================================================================

def infer_prob(pil_img_or_crop, out_hw):
    """Infer probability map at output height/width."""
    img_t = img_transform(pil_img_or_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()

def find_bbox(prob):
    """Find bounding box using threshold ladder."""
    for t in THRESH_LADDER:
        mask = prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            return ys.min(), ys.max(), xs.min(), xs.max()
    return None

def apply_zoom(pil_img, coarse_prob, h, w):
    """Apply detect-then-zoom logic. Returns zoomed prediction."""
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
            return final_prob, True

    return final_prob, False

def compute_metrics(pred, gt):
    """Compute Sm, MAE, mean Em, wFm."""
    fm = Fmeasure()
    wfm = WeightedFmeasure()
    sm = Smeasure()
    em = Emeasure()
    mae = MAE()

    fm.step(pred, gt)
    wfm.step(pred, gt)
    sm.step(pred, gt)
    em.step(pred, gt)
    mae.step(pred, gt)

    return {
        'Sm': sm.get_results()['sm'],
        'MAE': mae.get_results()['mae'],
        'Em': em.get_results()['em']['curve'].mean(),
        'wFm': wfm.get_results()['wfm'],
    }

# ============================================================================
# Main Analysis
# ============================================================================

def run_dataset(dataset_name):
    """Run T1 analysis on a single dataset."""
    print(f"\n{'='*80}")
    print(f"T1 — {dataset_name}")
    print(f"{'='*80}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)

    # Get image list
    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Found {len(fnames)} images")

    # Storage for per-image results
    per_image_results = []
    variant_aggregates = {
        'base': {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []},
        'floor_only': {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []},
        'zoom_only': {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []},
        'zoom_floor': {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []},
    }

    for i, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt_path = os.path.join(gt_dir, gt_name)
        img_path = os.path.join(img_dir, fname)

        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size

        # Base inference (no zoom, no floor)
        base_prob = infer_prob(pil_img, (h, w))

        # Variant 1: base (no processing)
        pred_base = (np.clip(base_prob, 0, 1) * 255).astype(np.uint8)
        if pred_base.shape != gt.shape:
            pred_base = cv2.resize(pred_base, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        metrics_base = compute_metrics(pred_base, gt)
        for key in metrics_base:
            variant_aggregates['base'][key].append(metrics_base[key])

        # Variant 2: floor only (no zoom)
        floor_prob = np.where(base_prob < FLOOR, 0.0, base_prob)
        pred_floor = (np.clip(floor_prob, 0, 1) * 255).astype(np.uint8)
        if pred_floor.shape != gt.shape:
            pred_floor = cv2.resize(pred_floor, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        metrics_floor = compute_metrics(pred_floor, gt)
        for key in metrics_floor:
            variant_aggregates['floor_only'][key].append(metrics_floor[key])

        # Variant 3: zoom only (no floor)
        zoom_prob, zoomed = apply_zoom(pil_img, base_prob, h, w)
        pred_zoom = (np.clip(zoom_prob, 0, 1) * 255).astype(np.uint8)
        if pred_zoom.shape != gt.shape:
            pred_zoom = cv2.resize(pred_zoom, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        metrics_zoom = compute_metrics(pred_zoom, gt)
        for key in metrics_zoom:
            variant_aggregates['zoom_only'][key].append(metrics_zoom[key])

        # Variant 4: zoom + floor (reported config)
        zoom_floor_prob = np.where(zoom_prob < FLOOR, 0.0, zoom_prob)
        pred_zoom_floor = (np.clip(zoom_floor_prob, 0, 1) * 255).astype(np.uint8)
        if pred_zoom_floor.shape != gt.shape:
            pred_zoom_floor = cv2.resize(pred_zoom_floor, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        metrics_zoom_floor = compute_metrics(pred_zoom_floor, gt)
        for key in metrics_zoom_floor:
            variant_aggregates['zoom_floor'][key].append(metrics_zoom_floor[key])

        per_image_results.append({
            'fname': fname,
            'base_Sm': metrics_base['Sm'],
            'base_MAE': metrics_base['MAE'],
            'base_Em': metrics_base['Em'],
            'base_wFm': metrics_base['wFm'],
            'floor_Sm': metrics_floor['Sm'],
            'floor_MAE': metrics_floor['MAE'],
            'floor_Em': metrics_floor['Em'],
            'floor_wFm': metrics_floor['wFm'],
            'zoom_Sm': metrics_zoom['Sm'],
            'zoom_MAE': metrics_zoom['MAE'],
            'zoom_Em': metrics_zoom['Em'],
            'zoom_wFm': metrics_zoom['wFm'],
            'zoom_floor_Sm': metrics_zoom_floor['Sm'],
            'zoom_floor_MAE': metrics_zoom_floor['MAE'],
            'zoom_floor_Em': metrics_zoom_floor['Em'],
            'zoom_floor_wFm': metrics_zoom_floor['wFm'],
        })

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(fnames)} processed...")

    # Save per-image results
    csv_path = os.path.join(results_dir, 'per_image_scores.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)
    print(f"Per-image results saved to {csv_path}")

    # Aggregate and print results
    print(f"\n## Summary Table\n")
    print(f"{'Variant':<15} {'Sm':<10} {'MAE':<10} {'Em (mean)':<12} {'wFm':<10}")
    print("-" * 60)

    for variant in ['base', 'floor_only', 'zoom_only', 'zoom_floor']:
        metrics_dict = variant_aggregates[variant]
        sm_mean = np.mean(metrics_dict['Sm'])
        mae_mean = np.mean(metrics_dict['MAE'])
        em_mean = np.mean(metrics_dict['Em'])
        wfm_mean = np.mean(metrics_dict['wFm'])

        print(f"{variant:<15} {sm_mean:.4f}     {mae_mean:.4f}     {em_mean:.4f}      {wfm_mean:.4f}")

    # Sanity check for zoom_floor variant against reported
    reported = REPORTED_METRICS[dataset_name]
    computed_zoom_floor = {
        'Sm': np.mean(variant_aggregates['zoom_floor']['Sm']),
        'MAE': np.mean(variant_aggregates['zoom_floor']['MAE']),
        'Em': np.mean(variant_aggregates['zoom_floor']['Em']),
        'wFm': np.mean(variant_aggregates['zoom_floor']['wFm']),
    }

    print(f"\n## Sanity Check (zoom + floor vs reported)\n")
    print(f"{'Metric':<10} {'Computed':<12} {'Reported':<12} {'Diff':<12} {'OK?':<10}")
    print("-" * 60)

    all_ok = True
    for metric in ['Sm', 'MAE', 'Em', 'wFm']:
        computed = computed_zoom_floor[metric]
        reported_val = reported[metric]
        diff = abs(computed - reported_val)
        ok = "✓" if diff <= 0.002 else "✗"
        if diff > 0.002:
            all_ok = False
        print(f"{metric:<10} {computed:.4f}       {reported_val:.4f}       {diff:.4f}       {ok:<10}")

    return all_ok, computed_zoom_floor

# ============================================================================
# Run Analysis
# ============================================================================

if __name__ == '__main__':
    all_datasets_ok = True
    results_summary = {}

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        ok, metrics = run_dataset(dataset)
        all_datasets_ok = all_datasets_ok and ok
        results_summary[dataset] = metrics
        if not ok:
            print(f"\n⚠ SANITY CHECK FAILED FOR {dataset}")

    # Save summary
    with open('results/phase0/t1_summary.txt', 'w') as f:
        f.write("T1 Sanity Check Results\n")
        f.write("="*80 + "\n\n")
        for dataset, metrics in results_summary.items():
            f.write(f"{dataset}:\n")
            for key, val in metrics.items():
                f.write(f"  {key}: {val:.4f}\n")
            f.write("\n")

    if all_datasets_ok:
        print(f"\n✓ ALL SANITY CHECKS PASSED. Ready to proceed with T2-T7.\n")
    else:
        print(f"\n✗ SANITY CHECK FAILED. Stop here.\n")
        sys.exit(1)
