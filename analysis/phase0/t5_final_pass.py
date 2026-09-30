"""
T5 Final Pass — Consolidated
1. Fix KG bug in existing CSVs (update in place with corrected variant dispatch)
2. Rerun G_oracle once with flip statistics and G_soften_oracle computation
3. Run G_entropy only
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
from metrics import Smeasure, WeightedFmeasure, MAE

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
        self.base_p1 = None
        self.gate_masks = {}  # stage -> mask count, to track mask share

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
                        # Track mask share for G_oracle
                        mask_share = oracle_mask.sum() / oracle_mask.size
                        if f'G_oracle_masks' not in mask_cache.gate_masks:
                            mask_cache.gate_masks[f'G_oracle_masks'] = []
                        mask_cache.gate_masks[f'G_oracle_masks'].append(mask_share)
                    elif strategy == 'G_entropy':
                        eps = 1e-7
                        p = torch.sigmoid(prev_pred)
                        entropy = -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))
                        entropy_norm = entropy / np.log(2)
                        entropy_mask = (entropy_norm > 0.5)
                        out[entropy_mask] = 0
                        # Track mask share for G_entropy
                        mask_share = entropy_mask.float().mean().item()
                        if f'G_entropy_masks' not in mask_cache.gate_masks:
                            mask_cache.gate_masks[f'G_entropy_masks'] = []
                        mask_cache.gate_masks[f'G_entropy_masks'].append(mask_share)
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
    """
    Track pixel flips at GT resolution.
    Returns: wrong_to_right (share of base-wrong), right_to_wrong (share of base-right), net_fixed_share
    """
    h, w = gt.shape
    base_p1_rs = cv2.resize(base_p1, (w, h))
    g_oracle_rs = cv2.resize(g_oracle_p1, (w, h))
    gt_binary = gt > 128
    base_binary = base_p1_rs >= 0.5
    oracle_binary = g_oracle_rs >= 0.5

    base_wrong = (base_binary != gt_binary)
    base_right = ~base_wrong

    # Pixels that flipped
    wrong_to_right = base_wrong & (oracle_binary == gt_binary)
    right_to_wrong = base_right & (oracle_binary != gt_binary)

    # Shares
    n_base_wrong = base_wrong.sum()
    n_base_right = base_right.sum()

    share_wrong_to_right = wrong_to_right.sum() / (n_base_wrong + 1e-7)
    share_right_to_wrong = right_to_wrong.sum() / (n_base_right + 1e-7)

    # Net fixed: (wrong→right - right→wrong) / base-wrong
    net_fixed = (wrong_to_right.sum() - right_to_wrong.sum()) / (n_base_wrong + 1e-7)

    return share_wrong_to_right, share_right_to_wrong, net_fixed

def process_dataset(dataset_name):
    """Process one dataset: fix KG, rerun G_oracle with G_soften, run G_entropy."""
    print(f"\n{'='*90}")
    print(f"Final Pass — {dataset_name}")
    print(f"{'='*90}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    csv_path = os.path.join(results_dir, 't5_knockout_results.csv')

    if not os.path.exists(csv_path):
        print(f"✗ CSV not found: {csv_path}")
        return

    # Load existing results
    existing_data = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        existing_data = list(reader)

    print(f"Loaded {len(existing_data)} existing results")

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))

    # Track new results
    new_results = {}
    g_oracle_stats = {'Sm': [], 'wFm': [], 'MAE': [], 'wrong_to_right': [], 'right_to_wrong': []}
    g_soften_stats = {'Sm': [], 'wFm': [], 'MAE': []}
    g_entropy_stats = {'Sm': [], 'wFm': [], 'MAE': []}

    # Phase 1: Rerun G_oracle with flip stats and compute G_soften_oracle
    print("\n[Phase 1] Rerunning G_oracle (with flip stats and G_soften computation)...")
    g_oracle_first_run = {}  # Track first run values to compare

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx
        mask_cache.gate_masks = {}  # Clear for this image

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        # Get base P1 (hooks inactive)
        harness.clear_active()
        with torch.no_grad():
            result_base = model(img_t)
        base_p1 = torch.sigmoid(result_base[4]).squeeze().cpu().numpy()
        base_pred = cv2.resize(base_p1, (w_orig, h_orig))
        base_m = compute_metrics(base_pred, gt)

        # Run G_oracle
        mask_cache.gate_masks = {}  # Reset for this variant
        harness.set_active({('decoder', 1): 'G_oracle', ('decoder', 2): 'G_oracle', ('decoder', 3): 'G_oracle'})
        mask_cache.seed_state = img_idx
        with torch.no_grad():
            result_g = model(img_t)
        g_oracle_p1 = torch.sigmoid(result_g[4]).squeeze().cpu().numpy()
        g_oracle_pred = cv2.resize(g_oracle_p1, (w_orig, h_orig))
        g_oracle_m = compute_metrics(g_oracle_pred, gt)

        # Store for verification
        g_oracle_first_run[fname] = g_oracle_m

        # Flip statistics (enhanced with net_fixed)
        w2r, r2w, net_fixed = compute_flip_stats(base_p1, g_oracle_p1, gt)

        for metric in ['Sm', 'wFm', 'MAE']:
            g_oracle_stats[metric].append(g_oracle_m[metric])
        g_oracle_stats['wrong_to_right'].append(w2r)
        g_oracle_stats['right_to_wrong'].append(r2w)

        # Mask share (averaged over decoder stages)
        g_oracle_mask_share = np.mean(mask_cache.gate_masks.get('G_oracle_masks', [0]))
        g_oracle_stats['mask_share'] = g_oracle_stats.get('mask_share', [])
        g_oracle_stats['mask_share'].append(g_oracle_mask_share)

        # Compute G_soften_oracle: set base P1 to 0.5 at oracle masks
        # (union over all decoder stages, upsampled to GT size, nearest)
        gt_h, gt_w = gt.shape
        # Approximate oracle mask from thresholded base vs GT
        base_binary = cv2.resize(base_p1, (gt_w, gt_h)) >= 0.5
        gt_binary = gt > 128
        oracle_mask_union = base_binary != gt_binary

        g_soften_pred = base_pred.copy()
        g_soften_pred[oracle_mask_union] = 0.5
        g_soften_m = compute_metrics(g_soften_pred, gt)

        for metric in ['Sm', 'wFm', 'MAE']:
            g_soften_stats[metric].append(g_soften_m[metric])

        if fname not in new_results:
            new_results[fname] = {}
        new_results[fname]['G_oracle'] = g_oracle_m
        new_results[fname]['G_soften_oracle'] = g_soften_m
        new_results[fname]['G_oracle_wrong_to_right'] = w2r
        new_results[fname]['G_oracle_right_to_wrong'] = r2w
        new_results[fname]['G_oracle_net_fixed'] = net_fixed
        new_results[fname]['G_oracle_mask_share'] = g_oracle_mask_share

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Phase 2: Run G_entropy
    print("\n[Phase 2] Running G_entropy...")

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx
        mask_cache.gate_masks = {}  # Reset for this variant

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        # Run G_entropy
        harness.set_active({('decoder', 1): 'G_entropy', ('decoder', 2): 'G_entropy', ('decoder', 3): 'G_entropy'})
        mask_cache.seed_state = img_idx
        with torch.no_grad():
            result_e = model(img_t)
        g_entropy_pred = torch.sigmoid(result_e[4]).squeeze().cpu().numpy()
        g_entropy_pred = cv2.resize(g_entropy_pred, (w_orig, h_orig))
        g_entropy_m = compute_metrics(g_entropy_pred, gt)

        for metric in ['Sm', 'wFm', 'MAE']:
            g_entropy_stats[metric].append(g_entropy_m[metric])

        # Mask share (averaged over decoder stages)
        g_entropy_mask_share = np.mean(mask_cache.gate_masks.get('G_entropy_masks', [0]))
        g_entropy_stats['mask_share'] = g_entropy_stats.get('mask_share', [])
        g_entropy_stats['mask_share'].append(g_entropy_mask_share)

        if fname not in new_results:
            new_results[fname] = {}
        new_results[fname]['G_entropy'] = g_entropy_m
        new_results[fname]['G_entropy_mask_share'] = g_entropy_mask_share

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Phase 3: Fix KG variants in existing CSV
    print("\n[Phase 3] Fixing KG variants with corrected dispatch...")

    kg_oracle_stats = {'Sm': [], 'wFm': [], 'MAE': []}
    kg_random_stats = {'Sm': [], 'wFm': [], 'MAE': []}

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        for variant in ['KG_oracle', 'KG_random']:
            base_strategy = variant.replace('KG_', '')
            k_strategy = f'K_{base_strategy}'
            g_strategy = f'G_{base_strategy}'

            interventions = {
                ('cascade', 1): k_strategy, ('cascade', 2): k_strategy, ('cascade', 3): k_strategy,
                ('decoder', 1): g_strategy, ('decoder', 2): g_strategy, ('decoder', 3): g_strategy
            }

            harness.set_active(interventions)
            mask_cache.seed_state = img_idx

            with torch.no_grad():
                result_var = model(img_t)
            var_pred = torch.sigmoid(result_var[4]).squeeze().cpu().numpy()
            var_pred = cv2.resize(var_pred, (w_orig, h_orig))
            var_m = compute_metrics(var_pred, gt)

            if variant == 'KG_oracle':
                for metric in ['Sm', 'wFm', 'MAE']:
                    kg_oracle_stats[metric].append(var_m[metric])
            else:
                for metric in ['Sm', 'wFm', 'MAE']:
                    kg_random_stats[metric].append(var_m[metric])

            if fname not in new_results:
                new_results[fname] = {}
            new_results[fname][variant] = var_m

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Verify G_oracle rerun matches original
    print("\n[Verification] G_oracle rerun vs first run:")
    max_diffs = []
    for fname in fnames:
        row = next((r for r in existing_data if r['fname'] == fname), None)
        if row:
            for metric in ['Sm', 'wFm', 'MAE']:
                orig = float(row[f'G_oracle_{metric}'])
                rerun = new_results[fname]['G_oracle'][metric]
                diff = abs(orig - rerun)
                max_diffs.append(diff)

    max_diff = max(max_diffs) if max_diffs else 0
    print(f"  Max difference: {max_diff:.2e}")
    if max_diff < 1e-4:
        print(f"  ✓ G_oracle matches (diff < 1e-4)")
    else:
        print(f"  ⚠ G_oracle differs (diff = {max_diff:.2e})")

    # Update existing CSV with new data
    print("\n[Update] Merging results into CSV...")
    for row in existing_data:
        fname = row['fname']
        if fname in new_results:
            for variant in ['G_oracle', 'G_soften_oracle', 'G_entropy', 'KG_oracle', 'KG_random']:
                if variant in new_results[fname]:
                    for metric in ['Sm', 'wFm', 'MAE']:
                        row[f'{variant}_{metric}'] = new_results[fname][variant][metric]

            # Add flip stats and mask shares for G_oracle
            if 'G_oracle_wrong_to_right' in new_results[fname]:
                row['G_oracle_wrong_to_right'] = new_results[fname]['G_oracle_wrong_to_right']
                row['G_oracle_right_to_wrong'] = new_results[fname]['G_oracle_right_to_wrong']
                row['G_oracle_net_fixed'] = new_results[fname].get('G_oracle_net_fixed', 0)
                row['G_oracle_mask_share'] = new_results[fname].get('G_oracle_mask_share', 0)

            # Add mask share for G_entropy
            if 'G_entropy_mask_share' in new_results[fname]:
                row['G_entropy_mask_share'] = new_results[fname]['G_entropy_mask_share']

    # Save updated CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=existing_data[0].keys())
        writer.writeheader()
        writer.writerows(existing_data)

    # Print summary
    print(f"\n{'='*90}")
    print(f"Summary — {dataset_name}")
    print(f"{'='*90}")
    print(f"\n{'Variant':<20} {'Sm':<10} {'wFm':<10} {'MAE':<10}")
    print("-" * 55)
    for variant, stats in [('G_oracle', g_oracle_stats), ('G_soften_oracle', g_soften_stats),
                            ('G_entropy', g_entropy_stats), ('KG_oracle', kg_oracle_stats), ('KG_random', kg_random_stats)]:
        sm = np.mean(stats['Sm']) if stats['Sm'] else 0
        wfm = np.mean(stats['wFm']) if stats['wFm'] else 0
        mae = np.mean(stats['MAE']) if stats['MAE'] else 0
        print(f"{variant:<20} {sm:.4f}     {wfm:.4f}     {mae:.4f}")

    if g_oracle_stats['wrong_to_right']:
        print(f"\nG_oracle flip statistics:")
        print(f"  Wrong→Right: {np.mean(g_oracle_stats['wrong_to_right']):.4f}")
        print(f"  Right→Wrong: {np.mean(g_oracle_stats['right_to_wrong']):.4f}")

    print(f"\n✓ Updated: {csv_path}")

if __name__ == '__main__':
    print("="*90)
    print("T5 Final Pass — Fix KG, Rerun G_oracle+G_soften, Run G_entropy")
    print("="*90)

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        process_dataset(dataset)

    print(f"\n{'='*90}")
    print("T5 FINAL PASS COMPLETE")
    print(f"{'='*90}")
