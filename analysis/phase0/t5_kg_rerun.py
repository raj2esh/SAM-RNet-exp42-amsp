"""
KG Rerun Only — Reruns KG_oracle and KG_random with the fix
Loads base results from existing t5_knockout_results.csv, replaces KG columns only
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

def rerun_kg_variants(dataset_name):
    """Rerun KG variants and update CSV."""
    print(f"\n{'='*80}")
    print(f"KG Rerun — {dataset_name}")
    print(f"{'='*80}")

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

    # Rerun KG variants
    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))

    kg_results = {}
    variant_stats = {'KG_oracle': {'Sm': [], 'wFm': [], 'MAE': []},
                     'KG_random': {'Sm': [], 'wFm': [], 'MAE': []}}

    for img_idx, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        mask_cache.gt_current = gt
        mask_cache.seed_state = img_idx

        img_t = img_transform(pil_img).unsqueeze(0).to(device)

        kg_results[fname] = {}

        for variant in ['KG_oracle', 'KG_random']:
            # KG dispatch with fix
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

            for key, val in var_m.items():
                kg_results[fname][f'{variant}_{key}'] = val
                variant_stats[variant][key].append(val)

        if (img_idx + 1) % 500 == 0:
            print(f"  {img_idx + 1}/{len(fnames)} done")

    # Update existing data with new KG results
    for row in existing_data:
        fname = row['fname']
        if fname in kg_results:
            for var in ['KG_oracle', 'KG_random']:
                for metric in ['Sm', 'wFm', 'MAE']:
                    row[f'{var}_{metric}'] = kg_results[fname][f'{var}_{metric}']

    # Save updated CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=existing_data[0].keys())
        writer.writeheader()
        writer.writerows(existing_data)

    # Print summary
    print(f"\nKG Metrics Summary:")
    print(f"{'Variant':<20} {'Sm':<10} {'wFm':<10} {'MAE':<10}")
    print("-" * 55)
    for var in ['KG_oracle', 'KG_random']:
        sm = np.mean(variant_stats[var]['Sm'])
        wfm = np.mean(variant_stats[var]['wFm'])
        mae = np.mean(variant_stats[var]['MAE'])
        print(f"{var:<20} {sm:.4f}     {wfm:.4f}     {mae:.4f}")

    print(f"\n✓ Updated: {csv_path}")

if __name__ == '__main__':
    print("T5 KG Rerun — Fix and Rerun KG_oracle and KG_random")

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        rerun_kg_variants(dataset)

    print(f"\n{'='*80}")
    print("KG RERUN COMPLETE")
    print(f"{'='*80}")
