#!/usr/bin/env python3
"""
build_swa_exp16.py -- within-run SWA for Exp.16 (PVTv2-b3), same procedure validated on
Phase 4 in the post-hoc analysis (2026-07-18): uniform-average the periodic checkpoints
(epoch 80/160/240/best@73), same coarse spacing as what was actually saved. On Phase 4 this
gave the single largest free win of the whole investigation (NC4K F-beta-w +0.027, zero extra
training) -- Exp.16 is the new best result but still trails the paper's ViT row specifically
on NC4K (Sa -0.003, Ef -0.013, Fbw -0.022), so this is the cheapest thing to try before
committing to a new training run.
"""
import os
import torch

CKPT_SWA = {
    "exp16_e80": "snapshots/SAM_RNet_Exp16/Net_epoch_80.pth",
    "exp16_e160": "snapshots/SAM_RNet_Exp16/Net_epoch_160.pth",
    "exp16_e240": "snapshots/SAM_RNet_Exp16/Net_epoch_240.pth",
    "exp16_best": "snapshots/SAM_RNet_Exp16/Net_epoch_best.pth",
}


def load_clean(path):
    sd = torch.load(path, map_location="cpu")
    return {k.replace("module.", ""): v for k, v in sd.items()}


def verify_compatible(state_dicts):
    ref_name, ref_sd = next(iter(state_dicts.items()))
    ref_keys = set(ref_sd.keys())
    for name, sd in state_dicts.items():
        keys = set(sd.keys())
        if keys != ref_keys:
            missing = ref_keys - keys
            extra = keys - ref_keys
            raise ValueError(f"{name} has mismatched keys vs {ref_name}: missing={missing}, extra={extra}")
        for k in ref_keys:
            if sd[k].shape != ref_sd[k].shape:
                raise ValueError(f"{name}.{k} shape {sd[k].shape} != {ref_name}.{k} shape {ref_sd[k].shape}")
    print(f"  OK -- all {len(state_dicts)} checkpoints have identical {len(ref_keys)} keys/shapes")
    return ref_keys


def average_state_dicts(state_dicts, keys):
    avg = {}
    for k in keys:
        tensors = [sd[k].float() for sd in state_dicts.values()]
        stacked = torch.stack(tensors, dim=0)
        avg[k] = stacked.mean(dim=0).to(tensors[0].dtype)
    return avg


os.makedirs("checkpoints", exist_ok=True)
print("=== Building within-run SWA (Exp.16: epoch 80/160/240/best) ===")
swa_sds = {name: load_clean(path) for name, path in CKPT_SWA.items()}
swa_keys = verify_compatible(swa_sds)
swa_avg = average_state_dicts(swa_sds, swa_keys)
torch.save(swa_avg, "checkpoints/exp16_swa.pth")
print("  saved -> checkpoints/exp16_swa.pth")
print("DONE")
