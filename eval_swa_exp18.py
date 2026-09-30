import os
import sys
import argparse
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

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True, choices=['CAMO', 'COD10K', 'NC4K'])
opt = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

CKPT = "checkpoints/exp18_swa_continue_bn.pth"
IMG_DIR = f"datasets/{opt.dataset}/Test/Imgs"
GT_DIR = f"datasets/{opt.dataset}/Test/GT"
OUT_DIR = f"results_swa/{opt.dataset}"
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_SIZE = 448

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print("Loaded checkpoint:", CKPT, "dataset:", opt.dataset)

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

fnames = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"Running plain SWA eval on {len(fnames)} {opt.dataset} images...")

FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()

for i, fname in enumerate(fnames):
    gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
    gt = cv2.imread(os.path.join(GT_DIR, gt_name), cv2.IMREAD_GRAYSCALE)
    pil_img = Image.open(os.path.join(IMG_DIR, fname)).convert("RGB")
    w, h = pil_img.size

    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=(h, w), mode='bilinear', align_corners=False)
    prob = prob.squeeze().cpu().numpy()

    pred = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, gt_name), pred)

    if pred.shape != gt.shape:
        pred_eval = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        pred_eval = pred
    FM.step(pred=pred_eval, gt=gt); WFM.step(pred=pred_eval, gt=gt); SM.step(pred=pred_eval, gt=gt)
    EM.step(pred=pred_eval, gt=gt); MAE.step(pred=pred_eval, gt=gt)

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(fnames)} done")

wfm = WFM.get_results()['wfm']
sm = SM.get_results()['sm']
em = EM.get_results()['em']['curve'].mean()
mae = MAE.get_results()['mae']
print(f"\n=== SWA (Exp.18) plain result: {opt.dataset} ===")
print(f"Sm={sm:.4f} MAE={mae:.4f} Em={em:.4f} wFm={wfm:.4f}")
print("DONE")
