#!/usr/bin/env python3
"""build_swa_continue_avg_exp18.py -- average the 5 student checkpoints from Exp.18's
real-SWA continuation run (epochs 5/10/15/20/25, one continuous low-lr trajectory resumed
from Exp.18's best checkpoint -- genuinely same-basin by construction)."""
import os
import torch

CKPT_DIR = "snapshots/SAM_RNet_Exp18_SWAcontinue/swa_checkpoints"
CKPTS = {
    f"e{n}": os.path.join(CKPT_DIR, f"student_epoch_{n}.pth")
    for n in [5, 10, 15, 20, 25]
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
            raise ValueError(f"{name} key mismatch vs {ref_name}")
        for k in ref_keys:
            if sd[k].shape != ref_sd[k].shape:
                raise ValueError(f"{name}.{k} shape mismatch")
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
print("=== Building real SWA average for Exp.18 (continuation epochs 5/10/15/20/25) ===")
sds = {name: load_clean(path) for name, path in CKPTS.items()}
keys = verify_compatible(sds)
avg = average_state_dicts(sds, keys)
torch.save(avg, "checkpoints/exp18_swa_continue.pth")
print("  saved -> checkpoints/exp18_swa_continue.pth")
print("DONE")
