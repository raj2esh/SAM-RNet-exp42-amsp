import os
import sys
import argparse
import numpy as np
import cv2

sys.path.insert(0, "evaluation")
import sod_metrics as M

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True)
opt = parser.parse_args()

GT_DIR = f"datasets/{opt.dataset}/Test/GT"

PRED_DIRS = {
    "exp18": f"/RJ/SAM-RNet-exp18-res448/results_zoom_floor008/{opt.dataset}",
    "exp20": f"/RJ/SAM-RNet-exp20-res512/results_zoom_exp20/{opt.dataset}",
    "exp21": f"/RJ/SAM-RNet-exp21-relabel-v2/results_zoom_exp21/{opt.dataset}",
    "exp23": f"/RJ/SAM-RNet-exp23-rrc/results_zoom_exp23/{opt.dataset}",
}
HOME = os.path.expanduser("~")
PRED_DIRS = {k: HOME + v for k, v in PRED_DIRS.items()}

FLOOR = 0.08

names = sorted(os.listdir(GT_DIR))
FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()

n_done = 0
for name in names:
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        continue
    probs = []
    for key, d in PRED_DIRS.items():
        p = cv2.imread(os.path.join(d, name), cv2.IMREAD_GRAYSCALE)
        if p is None:
            continue
        if p.shape != gt.shape:
            p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        probs.append(p.astype(np.float32) / 255.0)
    if len(probs) == 0:
        continue
    avg = np.mean(probs, axis=0)
    avg = np.where(avg < FLOOR, 0.0, avg)
    pred = (np.clip(avg, 0, 1) * 255).astype(np.uint8)

    FM.step(pred=pred, gt=gt); WFM.step(pred=pred, gt=gt); SM.step(pred=pred, gt=gt)
    EM.step(pred=pred, gt=gt); MAE.step(pred=pred, gt=gt)
    n_done += 1

wfm = WFM.get_results()['wfm']
sm = SM.get_results()['sm']
em = EM.get_results()['em']['curve'].mean()
mae = MAE.get_results()['mae']
print(f"=== 4-way ensemble (exp18+exp20+exp21+exp23, all +zoom+floor) result: {opt.dataset} (n={n_done}) ===")
print(f"Sm={sm:.4f} MAE={mae:.4f} Em={em:.4f} wFm={wfm:.4f}")
