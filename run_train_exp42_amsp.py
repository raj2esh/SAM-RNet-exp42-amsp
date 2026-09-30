#!/usr/bin/env python3
"""Run Train.py (Exp.42: Exp.26's exact recipe -- PVTv2-b3, res448, full SPA-Net loss
framework, paper's eq.6 boundary-density weight -- completely UNCHANGED. Train.py itself is
byte-identical to Exp.26's (verified via diff). The ONLY difference is which pseudo-label
data this experiment's Combination/Confidence directories contain: AMSP (Adaptive Multi-Round
SAM Prompting) output instead of Exp.13's original single-round SAM masks. See
generate_amsp_pseudolabels.py for the pseudo-label generation pipeline and
experiment_wscod.md's Exp.42 entry for the full design writeup. Smoke-tested: AMSP's
--adaptive_prompting=False mode is algorithmically identical to the existing pipeline (same
sampler, same SAM call, same fusion formula); the full pipeline's negative-prompt heuristics
were tightened after a smoke-test finding that they were over-triggering (see log)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.argv = [
    "Train.py",
    "--train_root", "./data_combined/TrainDataset/",
    "--val_root", "./datasets/CAMO/Test/",
    "--save_path", "./snapshots/SAM_RNet_Exp42/",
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
