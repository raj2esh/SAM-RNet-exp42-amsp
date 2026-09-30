"""
Phase 0.6b training: runs analysis/phase06/train_ft.py unchanged (same data, augmentation, losses,
optimiser, LR 1e-5 constant, consistency 1.0, 40 epochs, seed 0, L_rel for the head arm) with the
fixed-gate decoder installed.
  python train_fixed.py --arm FT-Af --save_path ... --log_csv ...
"""
import sys

import fixed_gate

fixed_gate.install()
import train_ft  # noqa: E402

train_ft.build_model = fixed_gate.build_model_fixed   # train_ft imported the name directly

argv = sys.argv[1:]
i = argv.index('--arm')
argv[i + 1] = fixed_gate.ARM_MAP[argv[i + 1]]
sys.argv = [sys.argv[0]] + argv
train_ft.main()
