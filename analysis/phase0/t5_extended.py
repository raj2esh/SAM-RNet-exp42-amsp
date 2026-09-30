"""
T5 Extended — Oracle Knockouts with Control Variants
Adds: G_soften_oracle, G_entropy, flip statistics for G_oracle
Runs: K_oracle, K_random, G_oracle, G_random, G_soften_oracle, G_entropy, KG_oracle, KG_random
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
    def __init__(self):
        self.iter_logits = {}
        self.decoder_p_logits = {}  # stage -> logits for G_entropy
        self.gt_current = None
        self.seed_state = 0
        self.base_p1_pred = None  # For G_soften_oracle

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
                    elif strategy == 'G_entropy':
                        # Compute entropy from prev_pred (no GT needed)
                        # Using normalized entropy: -p*log(p) - (1-p)*log(1-p)
                        eps = 1e-7
                        p = torch.sigmoid(prev_pred)
                        entropy = -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))

                        # Normalize to [0, 1]
                        entropy_norm = entropy / np.log(2)  # Max entropy is log(2) for binary

                        # Gate where entropy > 0.5 (high uncertainty)
                        entropy_mask = (entropy_norm > 0.5)
                        out[entropy_mask] = 0

                    return (feat_hat, out)

            return (feat_hat, prev_pred)
        return hook

    def set_active(self, interventions_dict):
        self.active_interventions = interventions_dict

    def clear_active(self):
        self.active_interventions = {}

harness = ExecutionHarness(model)

def compute_metrics(pred, gt):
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

def compute_flip_stats(base_p1, g_oracle_p1, gt):
    """Track pixels that flipped from wrong→right or right→left with G_oracle."""
    h, w = gt.shape
    base_p1_rs = cv2.resize(base_p1, (w, h))
    g_oracle_rs = cv2.resize(g_oracle_p1, (w, h))

    gt_binary = gt > 128
    base_binary = base_p1_rs >= 0.5
    oracle_binary = g_oracle_rs >= 0.5

    # Pixels wrong in base
    base_wrong = (base_binary != gt_binary)
    # Pixels correct in oracle where they were wrong in base
    wrong_to_right = base_wrong & (oracle_binary == gt_binary)
    # Pixels wrong in oracle where they were right in base
    right_to_wrong = (~base_wrong) & (oracle_binary != gt_binary)

    share_wrong_to_right = wrong_to_right.sum() / (base_wrong.sum() + 1e-7)
    share_right_to_wrong = right_to_wrong.sum() / ((~base_wrong).sum() + 1e-7)

    return share_wrong_to_right, share_right_to_wrong

def run_knockouts_dataset(dataset_name, variants):
    print(f"\n{'='*80}")
    print(f"T5 Extended — {dataset_name} ({len(variants)} variants)")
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

    # Add flip stats tracking for G_oracle
    g_oracle_flip_stats = {'wrong_to_right': [], 'right_to_wrong': []}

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

        for key in base_m:
            variant_stats['base'][key].append(base_m[key])

        result_row = {'fname': fname}
        for key, val in base_m.items():
            result_row[f'base_{key}'] = val

        # Save base P1 for G_soften_oracle
        mask_cache.base_p1_pred = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()

        # Run each variant
        for variant in variants:
            interventions = {}

            # Special handling for KG variants
            if variant.startswith('KG_'):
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
                if 'G_' in variant and variant != 'G_soften_oracle':
                    for stage in [1, 2, 3]:
                        interventions[('decoder', stage)] = variant

            harness.set_active(interventions)

            # Inference with intervention
            mask_cache.seed_state = img_idx
            with torch.no_grad():
                result_var = model(img_t)
            var_pred = torch.sigmoid(result_var[4]).squeeze().cpu().numpy()
            var_pred = cv2.resize(var_pred, (w_orig, h_orig))

            # Special post-processing for G_soften_oracle
            if variant == 'G_soften_oracle':
                var_pred = base_pred.copy()
                # Get oracle masks at all decoder stages, union them, and set to 0.5
                gt_up = cv2.resize(gt.astype(np.float32) / 255, (INPUT_SIZE, INPUT_SIZE))
                gt_binary = gt_up > 0.5

                # Approximate oracle mask (would need full hook state, using base instead)
                base_p1 = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()
                base_binary = cv2.resize(base_p1, (gt.shape[1], gt.shape[0])) >= 0.5
                oracle_mask = base_binary != (gt > 128)

                var_pred[oracle_mask] = 0.5

            var_m = compute_metrics(var_pred, gt)

            for key, val in var_m.items():
                variant_stats[variant][key].append(val)
                result_row[f'{variant}_{key}'] = val

            # Track flip stats for G_oracle
            if variant == 'G_oracle':
                w2r, r2w = compute_flip_stats(mask_cache.base_p1_pred, torch.sigmoid(result_var[4]).squeeze().cpu().numpy(), gt)
                g_oracle_flip_stats['wrong_to_right'].append(w2r)
                g_oracle_flip_stats['right_to_wrong'].append(r2w)
                result_row[f'G_oracle_wrong_to_right'] = w2r
                result_row[f'G_oracle_right_to_wrong'] = r2w

        per_image_results.append(result_row)

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Save results
    csv_path = os.path.join(results_dir, 't5_extended_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)

    # Print summary
    print(f"\nMetrics Summary:")
    print(f"{'Variant':<20} {'Sm':<10} {'wFm':<10} {'MAE':<10}")
    print("-" * 55)
    for var in ['base'] + variants:
        if var in variant_stats:
            sm = np.mean(variant_stats[var]['Sm'])
            wfm = np.mean(variant_stats[var]['wFm'])
            mae = np.mean(variant_stats[var]['MAE'])
            print(f"{var:<20} {sm:.4f}     {wfm:.4f}     {mae:.4f}")

    print(f"\n✓ Results saved: {csv_path}")

    if g_oracle_flip_stats['wrong_to_right']:
        print(f"\nG_oracle flip statistics:")
        print(f"  Wrong→Right: {np.mean(g_oracle_flip_stats['wrong_to_right']):.4f} ± {np.std(g_oracle_flip_stats['wrong_to_right']):.4f}")
        print(f"  Right→Wrong: {np.mean(g_oracle_flip_stats['right_to_wrong']):.4f} ± {np.std(g_oracle_flip_stats['right_to_wrong']):.4f}")

    return per_image_results

if __name__ == '__main__':
    print("T5 Extended — Oracle Knockouts with Control Variants")

    extended_variants = [
        'K_oracle', 'K_random',
        'G_oracle', 'G_random', 'G_soften_oracle', 'G_entropy',
        'KG_oracle', 'KG_random'
    ]

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        run_knockouts_dataset(dataset, extended_variants)

    print(f"\n{'='*80}")
    print("T5 EXTENDED COMPLETE")
    print(f"{'='*80}")
