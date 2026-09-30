import os
import sys
import argparse
import cv2
sys.path.insert(0, "evaluation")
import sod_metrics as M

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True)
opt = parser.parse_args()

GT_DIR = f"datasets/{opt.dataset}/Test/GT"
PRED_DIR = f"results_zoom_swa/{opt.dataset}"

FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()

names = sorted(os.listdir(GT_DIR))
for name in names:
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(os.path.join(PRED_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None or pred is None:
        continue
    if gt.shape != pred.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    FM.step(pred=pred, gt=gt); WFM.step(pred=pred, gt=gt); SM.step(pred=pred, gt=gt)
    EM.step(pred=pred, gt=gt); MAE.step(pred=pred, gt=gt)

wfm = WFM.get_results()['wfm']
sm = SM.get_results()['sm']
em = EM.get_results()['em']['curve'].mean()
mae = MAE.get_results()['mae']
print(f"=== SWA+zoom+floor result: {opt.dataset} ===")
print(f"Sm={sm:.4f} MAE={mae:.4f} Em={em:.4f} wFm={wfm:.4f}")
