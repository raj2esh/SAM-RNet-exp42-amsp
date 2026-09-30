#!/usr/bin/env python3
"""
recalibrate_bn_exp16.py -- BN recalibration for the exp16 SWA average, same procedure
validated on Phase 4's SWA (post-hoc analysis, 2026-07-18): reset all BatchNorm running
stats, then run real training-image batches through the model in train() mode (no grad) so
BN recomputes correct statistics for the AVERAGED weights specifically, before evaluating.

Note: exp16's CustomSAMRNetPVT has no SAA (deliberately -- it scales backbone capacity
b2->b3 instead of adding decoder machinery, unlike Phase4/exp15), so forward() takes only
`x`, no scribble kwarg -- matches Test_exp16.py's own `model(image)` call exactly.
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT
from utils.data_val import get_loader_scribble_noEdge

device = "cuda" if torch.cuda.is_available() else "cpu"

IN_PATH = "checkpoints/exp16_swa.pth"
OUT_PATH = "checkpoints/exp16_swa_bn.pth"
N_CALIBRATION_BATCHES = 150

loader = get_loader_scribble_noEdge(
    image_root="data_combined/TrainDataset/Imgs/",
    gt_root="data_combined/TrainDataset/Combination/",
    scribble_root="data_combined/TrainDataset/Scribble/",
    batchsize=10, trainsize=384, shuffle=True, num_workers=8,
)


def reset_bn_stats(model):
    n_reset = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None
            n_reset += 1
    return n_reset


print(f"=== Recalibrating BN for exp16 SWA average ===")
model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(IN_PATH, map_location=device)
model.load_state_dict(sd)

n_bn = reset_bn_stats(model)
print(f"  reset {n_bn} BatchNorm layers")

model.train()
with torch.no_grad():
    it = iter(loader)
    for i in range(N_CALIBRATION_BATCHES):
        try:
            images, gts, scribble, gt_smalls = next(it)
        except StopIteration:
            it = iter(loader)
            images, gts, scribble, gt_smalls = next(it)
        images = images.to(device)
        model(images)
        if (i + 1) % 50 == 0:
            print(f"  calibration batch {i + 1}/{N_CALIBRATION_BATCHES}")

model.eval()
torch.save(model.state_dict(), OUT_PATH)
print(f"  saved recalibrated checkpoint -> {OUT_PATH}")
print("DONE")
