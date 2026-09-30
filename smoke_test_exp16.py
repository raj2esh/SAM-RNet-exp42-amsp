import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT
from utils.data_val import get_loader_scribble_conf

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=== 1) construction + pretrained load ===")
model = CustomSAMRNetPVT(pretrained_path="pretrained/pvt_v2_b3.pth", channels=128).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  total params: {n_params:,} (expect ~larger than Phase4's PVTv2-b2 total)")

print("\n=== 2) real batch forward + backward ===")
loader = get_loader_scribble_conf(
    image_root="data_combined/TrainDataset/Imgs/",
    gt_root="data_combined/TrainDataset/Combination/",
    scribble_root="data_combined/TrainDataset/Scribble/",
    conf_root="data_combined/TrainDataset/Confidence/",
    batchsize=10, trainsize=384, shuffle=True, num_workers=2,
)
images, gts, scribble, gt_smalls, conf = next(iter(loader))
images = images.to(device)
gts = gts.to(device)

model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
optimizer.zero_grad()

preds = model(images)
assert len(preds) == 7
for i, p in enumerate(preds[:6]):
    assert torch.isfinite(p).all(), f"preds[{i}] non-finite"
for i, p in enumerate(preds[6]):
    assert torch.isfinite(p).all(), f"preds[6][{i}] non-finite"
print(f"  preds[4] (final) shape: {tuple(preds[4].shape)}")
print("  all outputs finite -- OK")

loss = sum(F.binary_cross_entropy_with_logits(p, gts) for p in preds[:4]) + \
    F.binary_cross_entropy_with_logits(preds[4], gts)
loss.backward()

n_total, n_grad, n_nan = 0, 0, 0
for n, p in model.named_parameters():
    n_total += 1
    if p.grad is not None:
        n_grad += 1
        if not torch.isfinite(p.grad).all():
            n_nan += 1
print(f"  params: {n_total}, with grad: {n_grad}, non-finite grad: {n_nan}")
assert n_nan == 0
assert n_grad > n_total * 0.9

optimizer.step()
print("  optimizer.step() OK")

print("\n=== 3) GPU memory check (batch=10, matches training config) ===")
if torch.cuda.is_available():
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  peak allocated: {mem_gb:.2f} GB (should comfortably fit in 49GB)")

print("\n=== 4) staged-training freeze/unfreeze still works ===")
model.set_backbone_trainable(False)
n_frozen = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
n_backbone_total = sum(1 for _ in model.backbone.parameters())
print(f"  backbone params frozen: {n_frozen}/{n_backbone_total}")
assert n_frozen == n_backbone_total
model.set_backbone_trainable(True)
n_frozen_after = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
assert n_frozen_after == 0
print("  unfreeze OK")

print("\nALL EXP.16 SMOKE TESTS PASSED")
