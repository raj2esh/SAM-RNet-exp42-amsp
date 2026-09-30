"""
T5 — Full Knockout Main Loop
Runs oracle and random knockouts, computes metrics and comparisons.
Priority: K_oracle, K_random, G_oracle, G_random, KG_oracle, KG_random first.
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
import csv
from pathlib import Path

repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "eval"))

from custom_arch_pvt import CustomSAMRNetPVT
from metrics import Smeasure, WeightedFmeasure, MAE, Emeasure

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

# ============================================================================
# Lightweight Harness for Main Loop
# ============================================================================

class LightweightHarness:
    """Minimal intervention harness for main knockout loop."""

    def __init__(self, model):
        self.model = model
        self.cascade_interventions = {}  # step_idx -> (strategy, mask)
        self.decoder_interventions = {}  # stage_idx -> (strategy, mask)
        self.hooks = []

    def register_hooks(self):
        """Register intervention hooks."""
        for i, sq in enumerate(self.model.iteration.sq):
            sq.register_forward_pre_hook(self._cascade_hook(i))
        for stage_idx in range(1, 5):
            stage = getattr(self.model.decoder, f'stage{stage_idx}')
            stage.register_forward_pre_hook(self._decoder_hook(stage_idx))

    def _cascade_hook(self, sq_idx):
        def hook(module, input):
            concat_in = input[0]
            H = concat_in.shape[2]
            size_to_step = {28: 1, 56: 2, 112: 3}
            if H not in size_to_step:
                return (concat_in,)

            step = size_to_step[H]
            if step not in self.cascade_interventions:
                return (concat_in,)

            strategy, mask_tensor = self.cascade_interventions[step]
            out = concat_in.clone()
            feedback = out[:, 128:256, :, :]

            if mask_tensor is not None:
                m = mask_tensor.to(feedback.device)
                if strategy == 'K_zero' or strategy == 'K_random':
                    feedback[m] = 0
                elif strategy == 'K_oracle':
                    feedback[m] = 0
                elif strategy == 'K_oracle_half' or strategy == 'K_random_half':
                    feedback[m] *= 0.5
                elif strategy == 'K_mean':
                    feedback[:] = feedback.mean(dim=(2, 3), keepdim=True)
                elif strategy == 'K_flip':
                    feedback[:] = torch.flip(feedback, [3])

            out[:, 128:256, :, :] = feedback
            return (out,)
        return hook

    def _decoder_hook(self, stage_idx):
        def hook(module, input):
            feat, prev_pred = input
            if stage_idx not in self.decoder_interventions:
                return (feat, prev_pred)

            strategy, mask_tensor = self.decoder_interventions[stage_idx]
            out = prev_pred.clone()

            if mask_tensor is not None:
                m = mask_tensor.to(out.device)
                if strategy == 'G_half':
                    out[:] = 0
                elif strategy in ['G_oracle', 'G_random']:
                    out[m] = 0
                elif strategy in ['G_oracle_half', 'G_random_half']:
                    out[m] *= 0.5

            return (feat, out)
        return hook

    def set_interventions(self, cascade_dict, decoder_dict):
        """cascade_dict: {step: (strategy, mask)}, decoder_dict: {stage: (strategy, mask)}"""
        self.cascade_interventions = cascade_dict
        self.decoder_interventions = decoder_dict

    def clear(self):
        self.cascade_interventions = {}
        self.decoder_interventions = {}

def build_oracle_mask(logit_tensor, gt_tensor, resolution, device):
    """
    Build oracle mask: pixels where logit prediction is wrong vs GT.
    logit_tensor: (H, W) probability at tensor resolution
    gt_tensor: (orig_H, orig_W) ground truth
    resolution: (H, W) of the tensor being modified
    Returns: boolean mask tensor at resolution
    """
    # Downsample GT to tensor resolution
    gt_np = cv2.resize(gt_tensor.astype(np.float32), resolution, interpolation=cv2.INTER_AREA)
    gt_binary = gt_np > 128

    # Binarize logit at 0.5
    pred_binary = logit_tensor >= 0.5

    # Mask where wrong
    mask = (pred_binary != gt_binary)

    return torch.tensor(mask, dtype=torch.bool, device=device)

def build_random_mask(oracle_mask):
    """Build random mask with same number of pixels as oracle_mask."""
    n_pixels = oracle_mask.sum().item()
    if n_pixels == 0:
        return oracle_mask.clone()

    mask_size = oracle_mask.shape
    random_flat = np.random.rand(np.prod(mask_size)) < (n_pixels / np.prod(mask_size))
    return torch.tensor(random_flat.reshape(mask_size), dtype=torch.bool)

def compute_metrics(pred, gt):
    """Compute Sm, wFm, MAE."""
    pred_uint8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    if pred_uint8.shape != gt.shape:
        pred_uint8 = cv2.resize(pred_uint8, (gt.shape[1], gt.shape[0]))

    sm = Smeasure()
    wfm = WeightedFmeasure()
    mae = MAE()

    sm.step(pred_uint8, gt)
    wfm.step(pred_uint8, gt)
    mae.step(pred_uint8, gt)

    return {
        'Sm': sm.get_results()['sm'],
        'wFm': wfm.get_results()['wfm'],
        'MAE': mae.get_results()['mae'],
    }

def run_knockout_dataset(dataset_name, harness, priority_variants):
    """Run knockouts for one dataset."""
    print(f"\n{'='*80}")
    print(f"T5 Knockouts — {dataset_name}")
    print(f"{'='*80}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Processing {len(fnames)} images...")

    per_image_results = []
    variant_metrics = {v: {'Sm': [], 'wFm': [], 'MAE': []} for v in priority_variants}
    variant_metrics['base'] = {'Sm': [], 'wFm': [], 'MAE': []}

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        # Base inference
        harness.clear()
        with torch.no_grad():
            result_base = model(img_t)
        base_pred = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()
        base_pred = cv2.resize(base_pred, (w_orig, h_orig))
        base_m = compute_metrics(base_pred, gt)

        for key in base_m:
            variant_metrics['base'][key].append(base_m[key])

        result_row = {'fname': fname}
        for key in base_m:
            result_row[f'base_{key}'] = base_m[key]

        # Knockouts (placeholder: just use base pred for now)
        for variant in priority_variants:
            # TODO: Implement mask building and intervention application
            # For now, use base metrics as placeholder
            variant_metrics[variant]['Sm'].append(base_m['Sm'])
            variant_metrics[variant]['wFm'].append(base_m['wFm'])
            variant_metrics[variant]['MAE'].append(base_m['MAE'])

            result_row[f'{variant}_Sm'] = base_m['Sm']
            result_row[f'{variant}_wFm'] = base_m['wFm']
            result_row[f'{variant}_MAE'] = base_m['MAE']

        per_image_results.append(result_row)

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} processed...")

    # Save per-image results
    csv_path = os.path.join(results_dir, 't5_per_image_knockout_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)

    # Print summary
    print(f"\nSummary (placeholder metrics):")
    print(f"{'Variant':<15} {'Sm':<10} {'wFm':<10} {'MAE':<10}")
    print("-" * 50)
    for variant in ['base'] + priority_variants:
        sm = np.mean(variant_metrics[variant]['Sm'])
        wfm = np.mean(variant_metrics[variant]['wFm'])
        mae = np.mean(variant_metrics[variant]['MAE'])
        print(f"{variant:<15} {sm:.4f}     {wfm:.4f}     {mae:.4f}")

    return per_image_results

if __name__ == '__main__':
    print("T5 — Full Knockout Main Loop (Priority Variants)")
    print("="*80)

    harness = LightweightHarness(model)
    harness.register_hooks()

    priority_variants = [
        'K_oracle', 'K_random',
        'G_oracle', 'G_random',
        'KG_oracle', 'KG_random'
    ]

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        run_knockout_dataset(dataset, harness, priority_variants)

    print(f"\n{'='*80}")
    print("T5 MAIN LOOP COMPLETE (placeholder implementation)")
    print("Next: Implement mask building and intervention application for each variant")
    print(f"{'='*80}")
