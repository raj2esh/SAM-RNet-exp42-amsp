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
sys.path.insert(0, "evaluation")
import sod_metrics as M

device = "cuda" if torch.cuda.is_available() else "cpu"

CKPT = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
IMG_DIR = "datasets/CAMO/Test/Imgs"
GT_DIR = "datasets/CAMO/Test/GT"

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
            return ys.min(), ys.max(), xs.min(), xs.max(), mask.sum() / mask.size
    return None


fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"Caching coarse+zoom passes on {len(fnames)} CAMO images...")

cache = []  # per image: (name, gt, coarse_prob, zoom_prob_or_None, y0p,y1p,x0p,x1p, area_frac)

for i, fname in enumerate(fnames):
    gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
    gt = cv2.imread(os.path.join(GT_DIR, gt_name), cv2.IMREAD_GRAYSCALE)
    pil_img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
    w, h = pil_img.size

    coarse_prob = infer_prob(pil_img, (h, w))
    bbox = find_bbox(coarse_prob)

    zoom_prob, y0p, y1p, x0p, x1p, area_frac = None, None, None, None, None, 1.0
    if bbox is not None:
        y0, y1, x0, x1, area_frac = bbox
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
        else:
            zoom_prob = None

    cache.append((fname, gt, coarse_prob, zoom_prob, y0p, y1p, x0p, x1p, area_frac))
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(fnames)} cached")

print("Caching done.\n")


def eval_config(cutoff, feather_px=0):
    FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()
    n_zoomed = 0
    for fname, gt, coarse_prob, zoom_prob, y0p, y1p, x0p, x1p, area_frac in cache:
        if gt is None:
            continue
        final_prob = coarse_prob.copy()
        if zoom_prob is not None and area_frac <= cutoff:
            n_zoomed += 1
            if feather_px <= 0:
                final_prob[y0p:y1p, x0p:x1p] = zoom_prob
            else:
                h, w = final_prob.shape
                ch, cw = zoom_prob.shape
                alpha = np.ones((ch, cw), dtype=np.float32)
                r = feather_px
                for k in range(r):
                    v = (k + 1) / r
                    if k < ch:
                        alpha[k, :] = np.minimum(alpha[k, :], v)
                        alpha[ch - 1 - k, :] = np.minimum(alpha[ch - 1 - k, :], v)
                    if k < cw:
                        alpha[:, k] = np.minimum(alpha[:, k], v)
                        alpha[:, cw - 1 - k] = np.minimum(alpha[:, cw - 1 - k], v)
                region = final_prob[y0p:y1p, x0p:x1p]
                final_prob[y0p:y1p, x0p:x1p] = alpha * zoom_prob + (1 - alpha) * region
        pred = (np.clip(final_prob, 0, 1) * 255).astype(np.uint8)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        FM.step(pred=pred, gt=gt); WFM.step(pred=pred, gt=gt); SM.step(pred=pred, gt=gt)
        EM.step(pred=pred, gt=gt); MAE.step(pred=pred, gt=gt)
    r = dict(
        wfm=WFM.get_results()['wfm'], sm=SM.get_results()['sm'],
        em=EM.get_results()['em']['curve'].mean(), mae=MAE.get_results()['mae'],
        n_zoomed=n_zoomed,
    )
    return r


print("=== Gate cutoff sweep (hard paste, no feather) ===")
for cutoff in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 1.0]:
    r = eval_config(cutoff, feather_px=0)
    print(f"cutoff={cutoff:.2f}  n_zoomed={r['n_zoomed']:4d}/{len(cache)}  "
          f"Sm={r['sm']:.4f} MAE={r['mae']:.4f} Em={r['em']:.4f} wFm={r['wfm']:.4f}")

print("\n=== Feathering at best-looking gate cutoffs (10px & 20px feather) ===")
for cutoff in [0.06, 0.10, 1.0]:
    for fp in [10, 20]:
        r = eval_config(cutoff, feather_px=fp)
        print(f"cutoff={cutoff:.2f} feather={fp:2d}px  n_zoomed={r['n_zoomed']:4d}/{len(cache)}  "
              f"Sm={r['sm']:.4f} MAE={r['mae']:.4f} Em={r['em']:.4f} wFm={r['wfm']:.4f}")
