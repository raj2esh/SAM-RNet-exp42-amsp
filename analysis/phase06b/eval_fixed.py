"""
Phase 0.6b evaluation: runs analysis/phase06/eval_ft.py unchanged with the fixed-gate decoder.
  python eval_fixed.py --arm FT-Af --ckpt <path|INIT> --tag ... --dataset ... --out ...
--ckpt INIT evaluates the epoch-0 model (Exp.42 weights + Phase 0.5 heads, fixed gates, no update);
its state_dict is saved to snapshots/phase06b/<arm>/Net_epoch_0.pth first.
"""
import os
import sys
import runpy

import torch

import fixed_gate

fixed_gate.install()
from trust_decoder import REPO  # noqa: E402

argv = sys.argv[1:]
i = argv.index('--arm')
arm = argv[i + 1]
argv[i + 1] = fixed_gate.ARM_MAP[arm]
j = argv.index('--ckpt')
if argv[j + 1] == 'INIT':
    rel = f'snapshots/phase06b/{arm}/Net_epoch_0.pth'
    os.makedirs(os.path.join(REPO, os.path.dirname(rel)), exist_ok=True)
    if not os.path.exists(os.path.join(REPO, rel)):
        torch.save(fixed_gate.build_model_fixed(fixed_gate.ARM_MAP[arm]).state_dict(), os.path.join(REPO, rel))
    argv[j + 1] = rel
sys.argv = [os.path.join(os.path.dirname(fixed_gate.HERE), 'phase06', 'eval_ft.py')] + argv
runpy.run_path(sys.argv[0], run_name='__main__')
