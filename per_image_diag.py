import os
import sys
import cv2
import numpy as np
sys.path.insert(0, "evaluation")
import sod_metrics as M

DATASET = "NC4K"
GT_DIR = f"datasets/{DATASET}/Test/GT"
PLAIN_DIR = f"results/{DATASET}"
ZOOM_DIR = f"results_zoom_valselected/{DATASET}"

names = sorted(os.listdir(GT_DIR))
rows = []
for name in names:
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    plain = cv2.imread(os.path.join(PLAIN_DIR, name), cv2.IMREAD_GRAYSCALE)
    zoom = cv2.imread(os.path.join(ZOOM_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None or plain is None or zoom is None:
        continue
    if plain.shape != gt.shape:
        plain = cv2.resize(plain, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    if zoom.shape != gt.shape:
        zoom = cv2.resize(zoom, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    em_p = M.Emeasure(); em_p.step(pred=plain, gt=gt)
    em_z = M.Emeasure(); em_z.step(pred=zoom, gt=gt)
    mae_p = M.MAE(); mae_p.step(pred=plain, gt=gt)
    mae_z = M.MAE(); mae_z.step(pred=zoom, gt=gt)

    e_plain = em_p.get_results()['em']['curve'].mean()
    e_zoom = em_z.get_results()['em']['curve'].mean()
    m_plain = mae_p.get_results()['mae']
    m_zoom = mae_z.get_results()['mae']

    gt_norm = (gt >= 128).astype(np.float32)
    plain_fg = (plain.astype(np.float32) / 255.0 >= 0.5).sum()
    zoom_fg = (zoom.astype(np.float32) / 255.0 >= 0.5).sum()
    gt_fg = gt_norm.sum()

    rows.append({
        "name": name,
        "e_delta": e_zoom - e_plain,
        "m_delta": m_zoom - m_plain,
        "gt_fg_frac": gt_fg / gt.size,
        "plain_fg_frac": plain_fg / gt.size,
        "zoom_fg_frac": zoom_fg / gt.size,
    })

rows.sort(key=lambda r: r["e_delta"])

print(f"N={len(rows)}")
print(f"Mean e_delta={np.mean([r['e_delta'] for r in rows]):.5f}  Mean m_delta={np.mean([r['m_delta'] for r in rows]):.5f}")
print()
print("=== WORST 20 Eφ REGRESSIONS (zoom hurt Eφ most) ===")
for r in rows[:20]:
    print(f"{r['name']:30s} eΔ={r['e_delta']:+.4f} mΔ={r['m_delta']:+.4f} gt_fg={r['gt_fg_frac']:.4f} plain_fg={r['plain_fg_frac']:.4f} zoom_fg={r['zoom_fg_frac']:.4f}")

print()
print("=== BEST 10 Eφ IMPROVEMENTS (zoom helped most) ===")
for r in rows[-10:]:
    print(f"{r['name']:30s} eΔ={r['e_delta']:+.4f} mΔ={r['m_delta']:+.4f} gt_fg={r['gt_fg_frac']:.4f} plain_fg={r['plain_fg_frac']:.4f} zoom_fg={r['zoom_fg_frac']:.4f}")

rows_m = sorted(rows, key=lambda r: -r["m_delta"])
print()
print("=== WORST 15 MAE REGRESSIONS (zoom added most error) ===")
for r in rows_m[:15]:
    print(f"{r['name']:30s} mΔ={r['m_delta']:+.4f} eΔ={r['e_delta']:+.4f} gt_fg={r['gt_fg_frac']:.4f} plain_fg={r['plain_fg_frac']:.4f} zoom_fg={r['zoom_fg_frac']:.4f}")

# correlate: is Eφ regression driven by added false-positive area (zoom_fg >> gt_fg) or by seam noise?
fp_added = [(r["zoom_fg_frac"] - r["plain_fg_frac"]) for r in rows[:20]]
print()
print(f"Among worst-20 Eφ regressions: mean (zoom_fg - plain_fg) = {np.mean(fp_added):+.5f}  (positive => zoom added foreground area)")
