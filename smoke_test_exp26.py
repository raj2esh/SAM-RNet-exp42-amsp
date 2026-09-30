import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from custom_arch_pvt import CustomSAMRNetPVT
from spa_losses import build_tier_masks_gpu
from utils.data_val import get_loader_scribble_conf


def boundary_density_weight(mask):
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)


device = "cuda"
model = CustomSAMRNetPVT(pretrained_path='pretrained/pvt_v2_b3.pth', channels=128).to(device)

loader = get_loader_scribble_conf(
    image_root="data_combined/TrainDataset/Imgs/",
    gt_root="data_combined/TrainDataset/Combination/",
    scribble_root="data_combined/TrainDataset/Scribble/",
    conf_root="data_combined/TrainDataset/Confidence/",
    batchsize=4, trainsize=448, shuffle=True, num_workers=2,
)
images, gts, scribble, gt_smalls, conf = next(iter(loader))
images, gts, scribble, conf = images.to(device), gts.to(device), scribble.to(device), conf.to(device).unsqueeze(1)

model.train()
preds = model(images)
M_scribble, scribble_label, M_pseudo = build_tier_masks_gpu(scribble, dilate_radius=3)

bw = boundary_density_weight(gts)
print("boundary weight shape:", tuple(bw.shape), "min/max/mean:",
      bw.min().item(), bw.max().item(), bw.mean().item())
assert bw.min().item() >= 1.0 and bw.max().item() <= 6.0, "weight out of expected [1,6] range"

pseudo_weight = M_pseudo * conf * bw
print("pseudo_weight shape:", tuple(pseudo_weight.shape))

from spa_losses import masked_bce_iou
loss_pseudo = masked_bce_iou(preds[4], gts, pseudo_weight)
loss_anchor = masked_bce_iou(preds[4], scribble_label, M_scribble)
total = loss_anchor + loss_pseudo
print("loss_anchor:", loss_anchor.item(), "loss_pseudo (boundary-weighted):", loss_pseudo.item())
total.backward()
n_grad = sum(1 for p in model.parameters() if p.grad is not None)
n_params = sum(1 for p in model.parameters())
print(f"backward OK: {n_grad}/{n_params} params received a gradient")
assert torch.isfinite(total)
print("SMOKE_TEST_PASSED")
