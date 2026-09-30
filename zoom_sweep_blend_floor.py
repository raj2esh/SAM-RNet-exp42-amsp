import os
import sys
import random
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

INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]
PAD_FRAC = 0.45
MIN_CROP_FRAC = 0.30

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


def build_cache(img_dir, gt_dir, fnames):
    cache = []
    for i, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        w, h = pil_img.size

        coarse_prob = infer_prob(pil_img, (h, w))
        bbox = find_bbox(coarse_prob)

        zoom_prob, y0p, y1p, x0p, x1p = None, None, None, None, None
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

        cache.append((fname, gt, coarse_prob, zoom_prob, y0p, y1p, x0p, x1p))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(fnames)} cached")
    return cache


def eval_config(cache, alpha, floor):
    FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()
    for fname, gt, coarse_prob, zoom_prob, y0p, y1p, x0p, x1p in cache:
        final_prob = coarse_prob.copy()
        if zoom_prob is not None:
            region = final_prob[y0p:y1p, x0p:x1p]
            final_prob[y0p:y1p, x0p:x1p] = alpha * zoom_prob + (1 - alpha) * region
        if floor > 0:
            final_prob = np.where(final_prob < floor, 0.0, final_prob)
        pred = (np.clip(final_prob, 0, 1) * 255).astype(np.uint8)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        FM.step(pred=pred, gt=gt); WFM.step(pred=pred, gt=gt); SM.step(pred=pred, gt=gt)
        EM.step(pred=pred, gt=gt); MAE.step(pred=pred, gt=gt)
    return dict(
        wfm=WFM.get_results()['wfm'], sm=SM.get_results()['sm'],
        em=EM.get_results()['em']['curve'].mean(), mae=MAE.get_results()['mae'],
    )


def run_dataset(name, img_dir, gt_dir, fnames):
    print(f"\n########## {name} (n={len(fnames)}) ##########")
    cache = build_cache(img_dir, gt_dir, fnames)
    print(f"Caching done for {name}.\n")
    print(f"=== {name}: alpha x floor sweep ===")
    results = {}
    for alpha in [0.3, 0.5, 0.7, 0.85, 1.0]:
        for floor in [0.0, 0.02, 0.05, 0.08]:
            r = eval_config(cache, alpha, floor)
            results[(alpha, floor)] = r
            print(f"alpha={alpha:.2f} floor={floor:.2f}  Sm={r['sm']:.4f} MAE={r['mae']:.4f} "
                  f"Em={r['em']:.4f} wFm={r['wfm']:.4f}")
    return results


# --- CAMO (val set) ---
CAMO_IMG = "datasets/CAMO/Test/Imgs"
CAMO_GT = "datasets/CAMO/Test/GT"
camo_fnames = sorted(f for f in os.listdir(CAMO_IMG) if f.lower().endswith((".jpg", ".jpeg", ".png")))
camo_results = run_dataset("CAMO", CAMO_IMG, CAMO_GT, camo_fnames)

# --- widened val: random held-out slice of TrainDataset (real GT, never used as loss signal) ---
TRAIN_IMG = "data_combined/TrainDataset/Imgs"
TRAIN_GT = "data_combined/TrainDataset/GT"
all_train = sorted(f for f in os.listdir(TRAIN_IMG) if f.lower().endswith((".jpg", ".jpeg", ".png")))
random.seed(42)
train_slice = sorted(random.sample(all_train, 500))
with open("widened_val_filelist.txt", "w") as f:
    f.write("\n".join(train_slice))
train_results = run_dataset("TRAIN-SLICE (widened val, n=500, seed=42)", TRAIN_IMG, TRAIN_GT, train_slice)

print("\n\n=== SUMMARY: best alpha/floor per dataset by wFm ===")
for name, results in [("CAMO", camo_results), ("TRAIN-SLICE", train_results)]:
    best_cfg = max(results.items(), key=lambda kv: kv[1]['wfm'])
    print(f"{name}: best wFm config = alpha={best_cfg[0][0]}, floor={best_cfg[0][1]} -> {best_cfg[1]}")
    best_em = max(results.items(), key=lambda kv: kv[1]['em'])
    print(f"{name}: best Em  config = alpha={best_em[0][0]}, floor={best_em[0][1]} -> {best_em[1]}")

print("\nDONE")
