import os
import sys
import cv2
import numpy as np

sys.path.insert(0, "evaluation")
import sod_metrics as M

FLOOR_255 = round(0.08 * 255)  # = 20

for dataset in ["CAMO", "COD10K", "NC4K"]:
    GT_DIR = f"datasets/{dataset}/Test/GT"
    SRC_DIR = f"results_zoom_valselected/{dataset}"
    OUT_DIR = f"results_zoom_floor008/{dataset}"
    os.makedirs(OUT_DIR, exist_ok=True)

    names = sorted(os.listdir(GT_DIR))
    FM = M.Fmeasure(); WFM = M.WeightedFmeasure(); SM = M.Smeasure(); EM = M.Emeasure(); MAE = M.MAE()
    n = 0
    for name in names:
        gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(os.path.join(SRC_DIR, name), cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            continue
        pred = np.where(pred < FLOOR_255, 0, pred).astype(np.uint8)
        cv2.imwrite(os.path.join(OUT_DIR, name), pred)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        FM.step(pred=pred, gt=gt); WFM.step(pred=pred, gt=gt); SM.step(pred=pred, gt=gt)
        EM.step(pred=pred, gt=gt); MAE.step(pred=pred, gt=gt)
        n += 1

    wfm = WFM.get_results()['wfm']
    sm = SM.get_results()['sm']
    em = EM.get_results()['em']['curve'].mean()
    mae = MAE.get_results()['mae']
    print(f"{dataset} (n={n}): Sm={sm:.4f} MAE={mae:.4f} Em={em:.4f} wFm={wfm:.4f}")

print("DONE")
