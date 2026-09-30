"""Score Exp.18's predictions on the TRAINING images against real GT -- compare against
SAM pseudo-labels (Sa=0.860, wFmeasure=0.831, MAE=0.035, meanEm=0.919) and Exp.16's own
trainset predictions (Sa=0.892, wFmeasure=0.845, MAE=0.021, meanEm=0.945)."""
import os
import sys
import cv2
from tqdm import tqdm

sys.path.insert(0, "evaluation")
import sod_metrics as M

GT_DIR = os.path.expanduser("~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/GT")
PRED_DIR = "results_trainset_exp18"

FM = M.Fmeasure()
WFM = M.WeightedFmeasure()
SM = M.Smeasure()
EM = M.Emeasure()
MAE = M.MAE()

names = sorted(os.listdir(GT_DIR))
print(f"Scoring {len(names)} Exp.18-on-trainset predictions vs real GT...")

for name in tqdm(names):
    gt_path = os.path.join(GT_DIR, name)
    pred_path = os.path.join(PRED_DIR, name)
    if not os.path.exists(pred_path):
        continue
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if gt is None or pred is None:
        continue
    if gt.shape != pred.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    FM.step(pred=pred, gt=gt)
    WFM.step(pred=pred, gt=gt)
    SM.step(pred=pred, gt=gt)
    EM.step(pred=pred, gt=gt)
    MAE.step(pred=pred, gt=gt)

fm = FM.get_results()['fm']
wfm = WFM.get_results()['wfm']
sm = SM.get_results()['sm']
em = EM.get_results()['em']
mae = MAE.get_results()['mae']

print()
print("=== Exp.18-on-TRAINSET prediction quality vs real GT ===")
print(
    'Smeasure:', round(sm, 3), '; ',
    'wFmeasure:', round(wfm, 3), '; ',
    'MAE:', round(mae, 3), '; ',
    'meanEm:', round(em['curve'].mean(), 3), '; ',
    'maxEm:', round(em['curve'].max(), 3), '; ',
    'meanFm:', round(fm['curve'].mean(), 3), '; ',
    'maxFm:', round(fm['curve'].max(), 3),
    sep=''
)
