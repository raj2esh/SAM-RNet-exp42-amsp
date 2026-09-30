"""
T5 Per-Step Analysis (Template)
Runs oracle/random variants per cascade step or per decoder stage.
Only launches IF T5 shows an oracle effect (oracle > random on 2+ datasets).

Per-image logging:
  - Share of pixels knocked out
  - Error rate on coarse-wrong pixels
  - Error rate on coarse-right pixels
  - Final metric delta vs base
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

class MaskCache:
    """Cache iteration logits and masks during forward pass."""
    def __init__(self):
        self.iter_logits = {}
        self.cascade_masks = {}
        self.decoder_masks = {}
        self.gt_current = None
        self.seed_state = 0

mask_cache = MaskCache()

class ExecutionHarness:
    """Harness that builds masks on-the-fly during forward pass."""

    def __init__(self, model):
        self.model = model
        self.active_interventions = {}
        self.hooks = []
        self.register_all_hooks()

    def register_all_hooks(self):
        """Register hooks on all intervention points."""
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
        """Sq hook with per-step granularity."""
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
        """Decoder hook with per-step granularity."""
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

    return {'Sm': sm.get_results()['sm'], 'wFm': wfm.get_results()['wfm'], 'MAE': mae.get_results()['mae']}

def run_perstep_analysis(dataset_name, step_type='cascade', step_indices=None):
    """
    Run per-step analysis.
    step_type: 'cascade' (steps 1,2,3) or 'decoder' (stages 1,2,3)
    step_indices: list of steps/stages to analyze
    """
    print(f"\n{'='*80}")
    print(f"T5 Per-Step Analysis — {dataset_name} ({step_type})")
    print(f"{'='*80}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Processing {len(fnames)} images...")

    per_image_results = []

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        # Base inference
        harness.clear_active()
        with torch.no_grad():
            result_base = model(img_t)
        base_pred = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()
        base_pred = cv2.resize(base_pred, (w_orig, h_orig))
        base_m = compute_metrics(base_pred, gt)

        result_row = {'fname': fname}
        for key, val in base_m.items():
            result_row[f'base_{key}'] = val

        # Run per-step variants
        for step in (step_indices or []):
            for variant in ['K_oracle', 'K_random'] if step_type == 'cascade' else ['G_oracle', 'G_random']:
                interventions = {(step_type, step): variant}
                harness.set_active(interventions)

                mask_cache.seed_state = img_idx
                with torch.no_grad():
                    result_var = model(img_t)
                var_pred = torch.sigmoid(result_var[4]).squeeze().cpu().numpy()
                var_pred = cv2.resize(var_pred, (w_orig, h_orig))
                var_m = compute_metrics(var_pred, gt)

                for key, val in var_m.items():
                    col_name = f"{step_type}_{step}_{variant}_{key}"
                    result_row[col_name] = val

        per_image_results.append(result_row)

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Save results
    csv_name = f"t5_perstep_{step_type}.csv"
    csv_path = os.path.join(results_dir, csv_name)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)

    print(f"✓ Saved: {csv_path}")

if __name__ == '__main__':
    print("="*80)
    print("T5 Per-Step Analysis (Template)")
    print("="*80)
    print("")
    print("USAGE: Edit step_indices and step_type below based on T5 results")
    print("  - If cascade shows oracle effect: run cascade steps [1, 2, 3]")
    print("  - If decoder shows oracle effect: run decoder stages [1, 2, 3]")
    print("")

    # EXAMPLE: Cascade per-step on all datasets
    # Uncomment and edit based on T5 findings
    # for dataset in ['CAMO', 'COD10K', 'NC4K']:
    #     run_perstep_analysis(dataset, step_type='cascade', step_indices=[1, 2, 3])

    print("No analysis configured (template mode).")
    print("Edit __main__ block to specify steps after T5 results reviewed.")
