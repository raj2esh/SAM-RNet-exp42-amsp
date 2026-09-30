"""
Quick verification: KG_oracle should differ from base and from K_oracle alone.
Tests on 5 CAMO images only.
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "eval"))

from custom_arch_pvt import CustomSAMRNetPVT

CKPT = "snapshots/SAM_RNet_Exp42/Net_epoch_best.pth"
INPUT_SIZE = 448
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class MaskCache:
    def __init__(self):
        self.iter_logits = {}
        self.gt_current = None
        self.seed_state = 0

mask_cache = MaskCache()

class ExecutionHarness:
    def __init__(self, model):
        self.model = model
        self.active_interventions = {}
        self.hooks = []
        self.register_all_hooks()

    def register_all_hooks(self):
        for i in range(4):
            self.model.iteration.iter_head.register_forward_hook(
                lambda m, i, o, idx=i: mask_cache.iter_logits.update({idx: o.detach()})
            )

        for sq_idx, sq in enumerate(self.model.iteration.sq):
            sq.register_forward_pre_hook(self._make_sq_hook(sq_idx))

        for stage_idx in range(1, 5):
            stage = getattr(self.model.decoder, f'stage{stage_idx}')
            stage.register_forward_pre_hook(self._make_decoder_hook(stage_idx))

    def _make_sq_hook(self, sq_idx):
        def hook(module, input):
            concat_in = input[0]
            H = concat_in.shape[2]

            size_to_step = {28: 1, 56: 2, 112: 3}
            if H not in size_to_step:
                return (concat_in,)

            step = size_to_step[H]
            point_key = ('cascade', step)

            if point_key in self.active_interventions:
                strategy = self.active_interventions[point_key]

                if step in mask_cache.iter_logits:
                    iter_logit = mask_cache.iter_logits[step]
                    iter_logit_np = torch.sigmoid(iter_logit).squeeze().cpu().numpy()
                    iter_up = cv2.resize(iter_logit_np, (H, H), interpolation=cv2.INTER_LINEAR)
                    pred_binary = iter_up >= 0.5

                    if mask_cache.gt_current is not None:
                        gt_ds = cv2.resize(mask_cache.gt_current.astype(np.float32),
                                         (H, H), interpolation=cv2.INTER_AREA)
                        gt_binary = gt_ds > 128

                        oracle_mask = (pred_binary != gt_binary)
                        out = concat_in.clone()
                        feedback = out[:, 128:256, :, :]
                        mask_tensor = torch.tensor(oracle_mask, dtype=torch.bool, device=feedback.device)
                        mask_dev = mask_tensor.unsqueeze(0).unsqueeze(0).expand_as(feedback)

                        if strategy == 'K_oracle':
                            feedback[mask_dev] = 0
                        elif strategy == 'K_random':
                            n_pixels = oracle_mask.sum()
                            random_mask = np.random.RandomState(mask_cache.seed_state).rand(*oracle_mask.shape) < (n_pixels / oracle_mask.size)
                            mask_dev_random = torch.tensor(random_mask, dtype=torch.bool, device=feedback.device)
                            mask_dev_random = mask_dev_random.unsqueeze(0).unsqueeze(0).expand_as(feedback)
                            feedback[mask_dev_random] = 0
                            mask_cache.seed_state += 1

                        out[:, 128:256, :, :] = feedback
                        return (out,)

            return (concat_in,)
        return hook

    def _make_decoder_hook(self, stage_idx):
        def hook(module, input):
            feat_hat, prev_pred = input
            point_key = ('decoder', stage_idx)

            if point_key in self.active_interventions:
                strategy = self.active_interventions[point_key]

                prev_pred_np = torch.sigmoid(prev_pred).squeeze().cpu().numpy()
                H, W = prev_pred_np.shape[-2:]

                pred_binary = prev_pred_np >= 0.5

                if mask_cache.gt_current is not None:
                    gt_ds = cv2.resize(mask_cache.gt_current.astype(np.float32),
                                     (W, H), interpolation=cv2.INTER_AREA)
                    gt_binary = gt_ds > 128

                    oracle_mask = (pred_binary != gt_binary)
                    mask_tensor = torch.tensor(oracle_mask, dtype=torch.bool, device=prev_pred.device)
                    mask_dev = mask_tensor.unsqueeze(0).unsqueeze(0).expand_as(prev_pred)

                    out = prev_pred.clone()

                    if strategy == 'G_oracle':
                        out[mask_dev] = 0
                    elif strategy == 'G_random':
                        n_pixels = oracle_mask.sum()
                        random_mask = np.random.RandomState(mask_cache.seed_state).rand(*oracle_mask.shape) < (n_pixels / oracle_mask.size)
                        mask_dev_random = torch.tensor(random_mask, dtype=torch.bool, device=prev_pred.device)
                        mask_dev_random = mask_dev_random.unsqueeze(0).unsqueeze(0).expand_as(prev_pred)
                        out[mask_dev_random] = 0
                        mask_cache.seed_state += 1

                    return (feat_hat, out)

            return (feat_hat, prev_pred)
        return hook

    def set_active(self, interventions_dict):
        self.active_interventions = interventions_dict

    def clear_active(self):
        self.active_interventions = {}

harness = ExecutionHarness(model)

print("="*80)
print("KG Variant Fix Verification (5 images)")
print("="*80)

img_dir = "datasets/CAMO/Test/Imgs"
gt_dir = "datasets/CAMO/Test/GT"

fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:5]

print(f"\nTesting {len(fnames)} images...\n")

for img_idx, fname in enumerate(fnames):
    gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
    gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
    pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")

    mask_cache.gt_current = gt
    mask_cache.seed_state = img_idx

    img_t = img_transform(pil_img).unsqueeze(0).to(device)

    results = {}

    # Base
    harness.clear_active()
    with torch.no_grad():
        result_base = model(img_t)
    base = torch.sigmoid(result_base[4]).squeeze().cpu().numpy().mean()
    results['base'] = base

    # K_oracle only
    harness.set_active({('cascade', 1): 'K_oracle', ('cascade', 2): 'K_oracle', ('cascade', 3): 'K_oracle'})
    mask_cache.seed_state = img_idx
    with torch.no_grad():
        result_k = model(img_t)
    k_only = torch.sigmoid(result_k[4]).squeeze().cpu().numpy().mean()
    results['K_oracle'] = k_only

    # G_oracle only
    harness.set_active({('decoder', 1): 'G_oracle', ('decoder', 2): 'G_oracle', ('decoder', 3): 'G_oracle'})
    mask_cache.seed_state = img_idx
    with torch.no_grad():
        result_g = model(img_t)
    g_only = torch.sigmoid(result_g[4]).squeeze().cpu().numpy().mean()
    results['G_oracle'] = g_only

    # KG_oracle combined (FIXED)
    harness.set_active({
        ('cascade', 1): 'K_oracle', ('cascade', 2): 'K_oracle', ('cascade', 3): 'K_oracle',
        ('decoder', 1): 'G_oracle', ('decoder', 2): 'G_oracle', ('decoder', 3): 'G_oracle'
    })
    mask_cache.seed_state = img_idx
    with torch.no_grad():
        result_kg = model(img_t)
    kg_oracle = torch.sigmoid(result_kg[4]).squeeze().cpu().numpy().mean()
    results['KG_oracle'] = kg_oracle

    print(f"{fname}:")
    print(f"  base:      {base:.4f}")
    print(f"  K_oracle:  {k_only:.4f} (Δ {k_only-base:+.4f})")
    print(f"  G_oracle:  {g_only:.4f} (Δ {g_only-base:+.4f})")
    print(f"  KG_oracle: {kg_oracle:.4f} (Δ {kg_oracle-base:+.4f})")

    # Check if different from base and from K alone
    kg_diff_base = abs(kg_oracle - base) > 1e-4
    kg_diff_k = abs(kg_oracle - k_only) > 1e-4
    kg_diff_g = abs(kg_oracle - g_only) > 1e-4

    status = "✓" if (kg_diff_base and (kg_diff_k or kg_diff_g)) else "✗"
    print(f"  {status} KG differs from base: {kg_diff_base}, from K: {kg_diff_k}, from G: {kg_diff_g}")
    print()

print("="*80)
print("Verification complete. If all ✓, KG fix is working.")
print("="*80)
