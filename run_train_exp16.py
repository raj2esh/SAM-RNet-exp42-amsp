#!/usr/bin/env python3
"""Run Train.py (Exp.16: Phase 4's exact recipe with the backbone scaled from PVTv2-b2 to
PVTv2-b3 -- backbone capacity was the single biggest lever of the whole investigation, and
this scales that lever further rather than adding more decoder-side machinery, which has
consistently failed to improve on Phase 4 (SAA, Phase 5a/5b)). No timm/HF-Hub patch needed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.argv = [
    "Train.py",
    "--train_root", "./data_combined/TrainDataset/",
    "--val_root", "./datasets/CAMO/Test/",
    "--save_path", "./snapshots/SAM_RNet_Exp16/",
    "--epoch", "300",
    "--batchsize", "10",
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
