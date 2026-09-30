#!/usr/bin/env python3
"""Run Train_swa_continue.py for Exp.18 (PVTv2-b3, 448 res, best plain checkpoint of the
investigation) -- resume from Net_epoch_best.pth, train 25 more epochs at constant lr=1e-5,
save a student checkpoint every 5 epochs (5/10/15/20/25) for later averaging. Same procedure
that closed Exp.16's COD10K Eφ gap to zero and cut its NC4K gap 27% -- never applied to
Exp.18's checkpoint. batchsize/trainsize match Exp.18's own original recipe (8 / 448)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.argv = [
    "Train_swa_continue.py",
    "--train_root", "./data_combined/TrainDataset/",
    "--val_root", "./datasets/CAMO/Test/",
    "--save_path", "./snapshots/SAM_RNet_Exp18_SWAcontinue/",
    "--resume_path", "./snapshots/SAM_RNet_Exp18/Net_epoch_best.pth",
    "--epoch", "26",
    "--lr", "1e-5",
    "--batchsize", "8",
    "--trainsize", "448",
    "--swa_save_every", "5",
    "--anchor_dilate_radius", "3",
    "--lambda1", "1.0",
    "--boundary_band_radius", "8",
    "--lambda2", "5.0",
    "--ema_decay", "0.999",
]

import runpy
runpy.run_path("Train_swa_continue.py", run_name="__main__")
