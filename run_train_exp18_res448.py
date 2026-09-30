#!/usr/bin/env python3
"""Run Train.py (Exp.18: Exp.16's exact recipe -- PVTv2-b3, no SAA, same losses, same
CosineAnnealingLR(T_max=40) schedule, unchanged -- with trainsize bumped 384 -> 448. Fbw is
a boundary-density metric and NC4K is the highest-resolution test set; downsampling to 384
may be destroying exactly the thin-boundary evidence that metric scores, and resolution has
never been varied anywhere in this investigation. Batchsize dropped 10 -> 8 to leave memory
headroom at the larger resolution (PVTv2-b3 forward/backward activations scale with
(448/384)^2 ~= 1.36x per image). One change only, on top of Exp.16 -- LR schedule
deliberately NOT also fixed here, to keep this a single-variable test (see Exp.17 for the
LR-fix run, in parallel on GPU4). No timm/HF-Hub patch needed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.argv = [
    "Train.py",
    "--train_root", "./data_combined/TrainDataset/",
    "--val_root", "./datasets/CAMO/Test/",
    "--save_path", "./snapshots/SAM_RNet_Exp18/",
    "--epoch", "300",
    "--batchsize", "8",
    "--trainsize", "448",
    "--anchor_dilate_radius", "3",
    "--lambda1", "1.0",
    "--boundary_band_radius", "8",
    "--lambda2", "5.0",
    "--ema_decay", "0.999",
    "--consistency_start_epoch", "40",
    "--consistency_ramp_end_epoch", "80",
    "--consistency_weight_max", "1.0",
]

import runpy
runpy.run_path("Train.py", run_name="__main__")
