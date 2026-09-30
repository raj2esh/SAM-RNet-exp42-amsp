import os
import sys
import cv2
from tqdm import tqdm

sys.path.insert(0, "evaluation")
import sod_metrics as M

GT_DIR = "datasets/NC4K/Test/GT"
PRED_DIR = "results_zoom/NC4K"

FM = M.Fmeasure()
WFM = M.WeightedFmeasure()
SM = M.Smeasure()
EM = M.Emeasure()
MAE = M.MAE()

names = sorted(os.listdir(GT_DIR))
per_image_wfm = {}

for name in tqdm(names):
    gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(os.path.join(PRED_DIR, name), cv2.IMREAD_GRAYSCALE)
    if gt is None or pred is None:
        continue
    if gt.shape != pred.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    FM.step(pred=pred, gt=gt)
    WFM.step(pred=pred, gt=gt)
    SM.step(pred=pred, gt=gt)
    EM.step(pred=pred, gt=gt)
    MAE.step(pred=pred, gt=gt)
    per_image_wfm[name] = WFM.weighted_fms[-1]

fm = FM.get_results()['fm']
wfm = WFM.get_results()['wfm']
sm = SM.get_results()['sm']
em = EM.get_results()['em']
mae = MAE.get_results()['mae']

print("\n=== Detect-then-zoom NC4K result ===")
print(f"Smeasure={sm:.3f} wFmeasure={wfm:.3f} MAE={mae:.3f} meanEm={em['curve'].mean():.3f} meanFm={fm['curve'].mean():.3f}")

worst50_names = """1714.png 172.png 5070.png 528.png 552.png 574.png 5802.png 3570.png 5003.png 3371.png
2888.png 3035.png 3609.png 755.png 4961.png 5071.png 5286.png 3646.png 4767.png 4763.png
5235.png 1210.png 4959.png 220.png 1211.png 4764.png 1186.png 5351.png 748.png 1548.png
956.png 4797.png 1282.png 3549.png 4699.png 4793.png 3536.png 4761.png 4105.png 521.png
94.png 5278.png 1007.png 3463.png 5521.png 2387.png 550.png 1736.png 3576.png 3554.png""".split()

moved_off_zero = 0
improved = []
for name in worst50_names:
    new_score = per_image_wfm.get(name)
    if new_score is not None:
        if new_score > 0.05:
            moved_off_zero += 1
        improved.append((name, new_score))

print(f"\nWorst-50 images with new wFm > 0.05 (moved meaningfully off zero): {moved_off_zero}/50")
improved.sort(key=lambda x: -x[1])
print("Top 10 most-improved worst-50 images (new wFm):")
for name, score in improved[:10]:
    print(f"  {name}: {score:.4f}")
print("Bottom 10 (still near-zero):")
for name, score in improved[-10:]:
    print(f"  {name}: {score:.4f}")
