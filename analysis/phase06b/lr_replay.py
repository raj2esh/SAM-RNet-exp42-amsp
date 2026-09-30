"""Replay Train.py LR schedule exactly: Adam(lr=1e-4) + CosineAnnealingLR(T_max=40, eta_min=1e-6),
scheduler.step() at the start of every epoch (for epoch in range(1, 200)); Train.py logs get_lr()[0]."""
import warnings
import torch
warnings.filterwarnings("ignore")
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([p], 1e-4, weight_decay=1e-4)
s = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=opt, T_max=40, eta_min=1e-6)
print("epoch  logged_get_lr()[0]  actual_optimizer_lr")
for epoch in range(1, 200):
    s.step()
    if epoch in (1, 40, 64, 80, 160, 174, 175, 199):
        print(f"{epoch:>5}  {s.get_lr()[0]:>18.6e}  {opt.param_groups[0]['lr']:>19.6e}")
