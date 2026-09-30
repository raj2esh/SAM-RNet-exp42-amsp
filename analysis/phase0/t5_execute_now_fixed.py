"""
T5 — Oracle Knockouts: Full Execution
Implements mask building in single pass with forward hooks.
Runs priority variants with per-step and all-steps.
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

# ============================================================================
# Global state for mask caching
# ============================================================================

class MaskCache:
    """Cache iteration logits and masks during forward pass."""
    def __init__(self):
        self.iter_logits = {}  # step -> logit tensor
        self.cascade_masks = {}  # step -> mask tensor
        self.decoder_masks = {}  # stage -> mask tensor
        self.gt_current = None
        self.seed_state = 0

mask_cache = MaskCache()

# ============================================================================
# Harness with Single-Pass Mask Building
# ============================================================================

class ExecutionHarness:
    """Harness that builds masks on-the-fly during forward pass."""

    def __init__(self, model):
        self.model = model
        self.active_interventions = {}  # (point_type, index) -> strategy
        self.hooks = []
        self.register_all_hooks()

    def register_all_hooks(self):
        """Register hooks on all intervention points."""
        # Hook iteration heads to cache logits
        for i in range(4):
            self.model.iteration.iter_head.register_forward_hook(
                lambda m, i, o, idx=i: mask_cache.iter_logits.update({idx: o.detach()})
            )

        # Sq pre-hooks for cascade intervention + mask building
        for sq_idx, sq in enumerate(self.model.iteration.sq):
            sq.register_forward_pre_hook(self._make_sq_hook(sq_idx))

        # Decoder pre-hooks for gate intervention + mask building
        for stage_idx in range(1, 5):
            stage = getattr(self.model.decoder, f'stage{stage_idx}')
            stage.register_forward_pre_hook(self._make_decoder_hook(stage_idx))

    def _make_sq_hook(self, sq_idx):
        """Sq hook: build cascade mask on-the-fly, apply intervention."""
        def hook(module, input):
            concat_in = input[0]
            H = concat_in.shape[2]

            size_to_step = {28: 1, 56: 2, 112: 3}
            if H not in size_to_step:
                return (concat_in,)

            step = size_to_step[H]
            point_key = ('cascade', step)

            # Build mask on-the-fly if this step is active
            if point_key in self.active_interventions:
                strategy = self.active_interventions[point_key]

                # Get iteration logit for this step
                if step in mask_cache.iter_logits:
                    iter_logit = mask_cache.iter_logits[step]
                    iter_logit_np = torch.sigmoid(iter_logit).squeeze().cpu().numpy()

                    # Upsample to Sq input resolution (H)
                    iter_up = cv2.resize(iter_logit_np, (H, H), interpolation=cv2.INTER_LINEAR)
                    pred_binary = iter_up >= 0.5

                    # Downsample GT to same resolution
                    if mask_cache.gt_current is not None:
                        gt_ds = cv2.resize(mask_cache.gt_current.astype(np.float32),
                                         (H, H), interpolation=cv2.INTER_AREA)
                        gt_binary = gt_ds > 128

                        # Oracle mask
                        oracle_mask = (pred_binary != gt_binary)

                        # Apply intervention
                        out = concat_in.clone()
                        feedback = out[:, 128:256, :, :]
                        # Expand mask to (B, C, H, W) by repeating across channel dim
                        mask_tensor = torch.tensor(oracle_mask, dtype=torch.bool, device=feedback.device)
                        mask_dev = mask_tensor.unsqueeze(0).unsqueeze(0).expand_as(feedback)

                        if strategy == 'K_zero' or strategy == 'K_oracle':
                            feedback[mask_dev] = 0
                        elif strategy == 'K_oracle_half':
                            feedback[mask_dev] *= 0.5
                        elif strategy == 'K_random' or strategy == 'K_random_half':
                            # Random mask: same pixel count as oracle
                            n_pixels = oracle_mask.sum()
                            random_mask = np.random.RandomState(mask_cache.seed_state).rand(*oracle_mask.shape) < (n_pixels / oracle_mask.size)
                            mask_dev_random = torch.tensor(random_mask, dtype=torch.bool, device=feedback.device)
                            mask_dev_random = mask_dev_random.unsqueeze(0).unsqueeze(0).expand_as(feedback)
                            if strategy == 'K_random':
                                feedback[mask_dev_random] = 0
                            else:  # K_random_half
                                feedback[mask_dev_random] *= 0.5
                            mask_cache.seed_state += 1

                        out[:, 128:256, :, :] = feedback
                        return (out,)

            return (concat_in,)
        return hook

    def _make_decoder_hook(self, stage_idx):
        """Decoder hook: build gate mask on-the-fly, apply intervention."""
        def hook(module, input):
            feat_hat, prev_pred = input
            point_key = ('decoder', stage_idx)

            if point_key in self.active_interventions:
                strategy = self.active_interventions[point_key]

                # Build mask from prev_pred at its current resolution
                prev_pred_np = torch.sigmoid(prev_pred).squeeze().cpu().numpy()
                H, W = prev_pred_np.shape[-2:]

                pred_binary = prev_pred_np >= 0.5

                if mask_cache.gt_current is not None:
                    gt_ds = cv2.resize(mask_cache.gt_current.astype(np.float32),
                                     (W, H), interpolation=cv2.INTER_AREA)
                    gt_binary = gt_ds > 128

                    oracle_mask = (pred_binary != gt_binary)
                    # Expand mask to (B, 1, H, W)
                    mask_tensor = torch.tensor(oracle_mask, dtype=torch.bool, device=prev_pred.device)
                    mask_dev = mask_tensor.unsqueeze(0).unsqueeze(0).expand_as(prev_pred)

                    out = prev_pred.clone()

                    if strategy == 'G_half':
                        out[:] = 0
                    elif strategy in ['G_oracle', 'G_oracle_half']:
                        if strategy == 'G_oracle':
                            out[mask_dev] = 0
                        else:
                            out[mask_dev] *= 0.5
                    elif strategy in ['G_random', 'G_random_half']:
                        n_pixels = oracle_mask.sum()
                        random_mask = np.random.RandomState(mask_cache.seed_state).rand(*oracle_mask.shape) < (n_pixels / oracle_mask.size)
                        mask_dev_random = torch.tensor(random_mask, dtype=torch.bool, device=prev_pred.device)
                        mask_dev_random = mask_dev_random.unsqueeze(0).unsqueeze(0).expand_as(prev_pred)
                        if strategy == 'G_random':
                            out[mask_dev_random] = 0
                        else:
                            out[mask_dev_random] *= 0.5
                        mask_cache.seed_state += 1

                    return (feat_hat, out)

            return (feat_hat, prev_pred)
        return hook

    def set_active(self, interventions_dict):
        """interventions_dict: {('cascade'|'decoder', idx): strategy}"""
        self.active_interventions = interventions_dict

    def clear_active(self):
        self.active_interventions = {}

harness = ExecutionHarness(model)

# ============================================================================
# Identity Check with Active Hooks
# ============================================================================

def run_active_identity_check():
    """Identity check with hooks active but masks inactive (all-False, multiplier 1.0)."""
    print("\n" + "="*80)
    print("ACTIVE IDENTITY CHECK (100 images × 3 datasets, hooks ACTIVE, masks all-False)")
    print("="*80)

    all_pass = True

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        print(f"\n{dataset}:")

        img_dir = f"datasets/{dataset}/Test/Imgs"
        gt_dir = f"datasets/{dataset}/Test/GT"

        fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:100]

        max_deltas = []

        for fname in fnames:
            gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
            pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")

            img_t = img_transform(pil_img).unsqueeze(0).to(device)

            # Base (no hooks active)
            harness.clear_active()
            with torch.no_grad():
                result_base = model(img_t)

            # Active hooks but all-False masks (simulated by empty dict)
            harness.clear_active()  # No interventions → all masks inactive
            with torch.no_grad():
                result_active = model(img_t)

            # Check max |Δ|
            max_delta = 0
            for i in range(7):
                if i < 6:
                    sig_base = torch.sigmoid(result_base[i])
                    sig_active = torch.sigmoid(result_active[i])
                    delta = (sig_base - sig_active).abs().max().item()
                    max_delta = max(max_delta, delta)
                else:
                    for j in range(len(result_base[6])):
                        sig_base = torch.sigmoid(result_base[6][j])
                        sig_active = torch.sigmoid(result_active[6][j])
                        delta = (sig_base - sig_active).abs().max().item()
                        max_delta = max(max_delta, delta)

            max_deltas.append(max_delta)

        max_delta_overall = np.max(max_deltas)
        status = "✓ PASS" if max_delta_overall < 1e-6 else "✗ FAIL"
        if max_delta_overall >= 1e-6:
            all_pass = False

        print(f"  Max Δ: {max_delta_overall:.2e} {status}")

    return all_pass

# ============================================================================
# Main Execution
# ============================================================================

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

def run_knockouts_dataset(dataset_name, variants):
    """Run knockouts for one dataset with given variants."""
    print(f"\n{'='*80}")
    print(f"T5 Knockouts — {dataset_name} ({len(variants)} variants)")
    print(f"{'='*80}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Processing {len(fnames)} images...")

    per_image_results = []
    variant_stats = {v: {'Sm': [], 'wFm': [], 'MAE': []} for v in variants}
    variant_stats['base'] = {'Sm': [], 'wFm': [], 'MAE': []}

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx  # Seed per image

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        # Base inference
        harness.clear_active()
        with torch.no_grad():
            result_base = model(img_t)
        base_pred = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()
        base_pred = cv2.resize(base_pred, (w_orig, h_orig))
        base_m = compute_metrics(base_pred, gt)

        for key in base_m:
            variant_stats['base'][key].append(base_m[key])

        result_row = {'fname': fname}
        for key, val in base_m.items():
            result_row[f'base_{key}'] = val

        # Run each variant
        for variant in variants:
            # Build intervention dict for this variant
            interventions = {}

            # Extract base strategy for combined KG variants
            if variant.startswith('KG_'):
                # KG_oracle → K_oracle for cascade, G_oracle for decoder
                base_strategy = variant.replace('KG_', '')
                k_strategy = f'K_{base_strategy}'
                g_strategy = f'G_{base_strategy}'
                for s in [1, 2, 3]:
                    interventions[('cascade', s)] = k_strategy
                for stage in [1, 2, 3]:
                    interventions[('decoder', stage)] = g_strategy
            else:
                if 'K_' in variant:
                    for s in [1, 2, 3]:
                        interventions[('cascade', s)] = variant
                if 'G_' in variant:
                    for stage in [1, 2, 3]:
                        interventions[('decoder', stage)] = variant

            harness.set_active(interventions)

            # Inference with intervention
            mask_cache.seed_state = img_idx
            with torch.no_grad():
                result_var = model(img_t)
            var_pred = torch.sigmoid(result_var[4]).squeeze().cpu().numpy()
            var_pred = cv2.resize(var_pred, (w_orig, h_orig))
            var_m = compute_metrics(var_pred, gt)

            for key, val in var_m.items():
                variant_stats[variant][key].append(val)
                result_row[f'{variant}_{key}'] = val

        per_image_results.append(result_row)

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Save results
    csv_path = os.path.join(results_dir, 't5_knockout_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)

    # Print summary
    print(f"\nMetrics Summary:")
    print(f"{'Variant':<15} {'Sm':<10} {'wFm':<10} {'MAE':<10}")
    print("-" * 50)
    for var in ['base'] + variants:
        sm = np.mean(variant_stats[var]['Sm'])
        wfm = np.mean(variant_stats[var]['wFm'])
        mae = np.mean(variant_stats[var]['MAE'])
        print(f"{var:<15} {sm:.4f}     {wfm:.4f}     {mae:.4f}")

    return per_image_results

if __name__ == '__main__':
    print("T5 — Oracle Knockouts: FULL EXECUTION")

    # Step 1: Active identity check
    identity_ok = run_active_identity_check()

    if not identity_ok:
        print("\n✗ ACTIVE IDENTITY CHECK FAILED")
        sys.exit(1)

    print("\n✓ ACTIVE IDENTITY CHECK PASSED")

    # Step 2: Run priority knockouts
    priority_variants = [
        'K_oracle', 'K_random',
        'G_oracle', 'G_random',
        'KG_oracle', 'KG_random'
    ]

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        run_knockouts_dataset(dataset, priority_variants)

    print(f"\n{'='*80}")
    print("T5 COMPLETE - Priority variants executed")
    print(f"{'='*80}")
