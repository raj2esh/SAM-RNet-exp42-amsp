#!/usr/bin/env python3
"""recalibrate_bn_swacont_exp18.py -- BN recalibration for Exp.18's real-SWA-continuation
average. Same procedure as Exp.16's: reset BN running stats, run real training batches
through the model in train() mode (no grad) to recompute correct statistics for the
averaged weights."""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT
from utils.data_val import get_loader_scribble_noEdge

device = "cuda" if torch.cuda.is_available() else "cpu"

IN_PATH = "checkpoints/exp18_swa_continue.pth"
OUT_PATH = "checkpoints/exp18_swa_continue_bn.pth"
N_CALIBRATION_BATCHES = 150

loader = get_loader_scribble_noEdge(
    image_root="data_combined/TrainDataset/Imgs/",
    gt_root="data_combined/TrainDataset/Combination/",
    scribble_root="data_combined/TrainDataset/Scribble/",
    batchsize=4, trainsize=448, shuffle=True, num_workers=8,
)


def reset_bn_stats(model):
    n_reset = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None
            n_reset += 1
    return n_reset


print("=== Recalibrating BN for Exp.18 real-SWA-continuation average ===")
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
