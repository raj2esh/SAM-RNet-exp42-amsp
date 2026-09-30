#!/usr/bin/env python3
"""Run Train.py (Exp.26: Exp.18's exact recipe -- PVTv2-b3, res448, full SPA-Net loss
framework -- plus the paper's own eq.6 boundary-density weight (omega = 1 + 5*|avgpool(M)-M|)
folded into the Tier-2 pseudo-label loss weight. This is literally the paper's own weighting
scheme, dropped when Exp.13 built the Two-Tier Confidence Loss (tier/confidence weighting
replaced it) and never reinstated -- Exp.13's own log entry at the time flagged this as 'a
real loss of raw supervision density' that L_boundary/L_consistency/SAA were meant to
compensate for, but SAA (one of the three) later turned out to be a negative result and was
dropped, so the compensation was never complete. Targets boundary sharpness directly --
exactly the character of the NC4K Eφ weak point that six independent fixes (SWA, blend,
floor, widened-val, RRC-retrain, ensembling) failed to move. Smoke-tested: boundary weight
range [1.0, ~6.0] as expected, gradients flow correctly through the reweighted loss."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.argv = [
    "Train.py",
    "--train_root", "./data_combined/TrainDataset/",
    "--val_root", "./datasets/CAMO/Test/",
    "--save_path", "./snapshots/SAM_RNet_Exp26/",
    "--epoch", "200",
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
