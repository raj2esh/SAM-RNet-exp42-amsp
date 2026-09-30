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
GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/datasets/NC4K/Test/GT")
INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_prob(pil_img, out_hw):
    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()


test_names = ["1714.png", "172.png", "5070.png", "528.png", "552.png", "574.png", "5802.png"]

for fname in test_names:
    jpg = os.path.join(IMG_DIR, fname.replace('.png', '.jpg'))
    pil_img = Image.open(jpg).convert("RGB")
    w, h = pil_img.size
    coarse_prob = infer_prob(pil_img, (h, w))

    gt = cv2.imread(os.path.join(GT_DIR, fname), cv2.IMREAD_GRAYSCALE)
    gt_bin = (gt > 127)
    gt_ys, gt_xs = np.where(gt_bin)
    gt_bbox = (gt_ys.min(), gt_ys.max(), gt_xs.min(), gt_xs.max()) if len(gt_ys) else None

    bbox = None
    found_t = None
    for t in THRESH_LADDER:
        mask = coarse_prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            bbox = (ys.min(), ys.max(), xs.min(), xs.max())
            found_t = t
            break

    # IoU between predicted bbox region and GT bbox region (rectangle IoU, cheap proxy)
    if bbox and gt_bbox:
        y0, y1, x0, x1 = bbox
        gy0, gy1, gx0, gx1 = gt_bbox
        iy0, iy1 = max(y0, gy0), min(y1, gy1)
        ix0, ix1 = max(x0, gx0), min(x1, gx1)
        inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
        area_pred = (y1 - y0) * (x1 - x0)
        area_gt = (gy1 - gy0) * (gx1 - gx0)
        union = area_pred + area_gt - inter
        iou = inter / union if union > 0 else 0
        # does predicted bbox CONTAIN the GT object's centroid?
        gt_cy, gt_cx = gt_ys.mean(), gt_xs.mean()
        contains_centroid = (y0 <= gt_cy <= y1) and (x0 <= gt_cx <= x1)
    else:
        iou, contains_centroid = None, None

    iou_str = f"{iou:.3f}" if iou is not None else "N/A"
    print(f"{fname}: gt_bbox={gt_bbox}, pred_bbox={bbox} (t={found_t}), "
          f"bbox_IoU={iou_str}, contains_gt_centroid={contains_centroid}")
