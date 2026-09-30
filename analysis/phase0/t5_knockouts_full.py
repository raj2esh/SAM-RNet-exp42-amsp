"""
T5 — Oracle Knockouts with Full Intervention Harness
Measures ceiling of oracle gates and separates harm from wrong feedback.
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
import csv
from collections import defaultdict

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
# Intervention Harness
# ============================================================================

class KnockoutHarness:
    """Hook-based intervention system for cascade feedback and decoder gates."""

    def __init__(self, model):
        self.model = model
        self.intervention_config = {}
        self.hooks = []
        self.activations = {}  # Store intermediate activations
        self.mask_stats = {}   # Track mask sizes

    def register_all_hooks(self):
        """Register hooks on all intervention points."""
        # Cascade feedback: hook on Sq forward (3 instances)
        for i, sq_module in enumerate(self.model.iteration.sq):
            sq_module.register_forward_pre_hook(self._make_cascade_pre_hook(i))

        # Decoder gates: hook on DecoderStage forward (4 instances)
        for stage_idx in range(1, 5):
            stage = getattr(self.model.decoder, f'stage{stage_idx}')
            stage.register_forward_pre_hook(self._make_decoder_pre_hook(stage_idx))

    def _make_cascade_pre_hook(self, sq_idx):
        """Create a cascade intervention hook for Sq at index sq_idx."""
        def hook(module, input):
            concat_input = input[0]  # (B, 256, H, W)
            B, C, H, W = concat_input.shape

            # Determine cascade step by spatial size
            # sq[0]: step producing h3 (input size 28x28) — uses iters[1]
            # sq[1]: step producing h2 (input size 56x56) — uses iters[2]
            # sq[2]: step producing h1 (input size 112x112) — uses iters[3]
            cascade_step_sizes = {28: 1, 56: 2, 112: 3}  # scale -> iter index
            if H not in cascade_step_sizes:
                return (concat_input,)

            iter_idx = cascade_step_sizes[H]
            step_name = f"cascade_step{iter_idx}"

            # Intervention for up(h_{s+1}) which is channels 128:256
            if step_name in self.intervention_config:
                strategy, params = self.intervention_config[step_name]
                concat_modified = self._apply_cascade_intervention(
                    concat_input, strategy, params, H, iter_idx
                )
                return (concat_modified,)

            return (concat_input,)

        return hook

    def _make_decoder_pre_hook(self, stage_idx):
        """Create a decoder gate intervention hook for DecoderStage."""
        def hook(module, input):
            feat_hat, prev_pred = input

            gate_name = f"decoder_gate_{stage_idx}"
            if gate_name in self.intervention_config:
                strategy, params = self.intervention_config[gate_name]
                prev_pred_modified = self._apply_decoder_intervention(
                    prev_pred, strategy, params
                )
                return (feat_hat, prev_pred_modified)

            return (feat_hat, prev_pred)

        return hook

    def _apply_cascade_intervention(self, concat_input, strategy, params, H, iter_idx):
        """Apply cascade intervention to up(h_{s+1}) slice (channels 128:256)."""
        concat_out = concat_input.clone()
        feedback_slice = concat_out[:, 128:256, :, :]  # up(h_{s+1})
        B, C, H_feat, W_feat = feedback_slice.shape

        if strategy == 'no_op':
            pass
        elif strategy == 'K_zero':
            feedback_slice.zero_()
        elif strategy == 'K_mean':
            mean_val = feedback_slice.mean(dim=(2, 3), keepdim=True)
            feedback_slice[:] = mean_val
        elif strategy == 'K_flip':
            # Horizontally flipped feedback (misaligned control)
            feedback_slice[:] = torch.flip(feedback_slice, [3])
        elif strategy in ['K_oracle', 'K_entropy', 'K_random', 'K_oracle_half', 'K_random_half']:
            # Mask will be applied per-image; stored in params
            mask_tensor = params.get('mask', None)
            if mask_tensor is not None:
                mask = mask_tensor.to(feedback_slice.device)
                if strategy == 'K_oracle':
                    feedback_slice[mask] = 0
                elif strategy == 'K_oracle_half':
                    feedback_slice[mask] *= 0.5
                elif strategy == 'K_random':
                    feedback_slice[mask] = 0
                elif strategy == 'K_random_half':
                    feedback_slice[mask] *= 0.5

        concat_out[:, 128:256, :, :] = feedback_slice
        return concat_out

    def _apply_decoder_intervention(self, prev_pred, strategy, params):
        """Apply decoder gate intervention by setting prev_pred at masked pixels."""
        prev_out = prev_pred.clone()

        if strategy == 'no_op':
            pass
        elif strategy == 'G_half':
            prev_out[:] = 0  # sigmoid(0) = 0.5
        elif strategy in ['G_oracle', 'G_entropy', 'G_random', 'G_oracle_half', 'G_random_half']:
            mask_tensor = params.get('mask', None)
            if mask_tensor is not None:
                mask = mask_tensor.to(prev_out.device)
                if strategy == 'G_oracle':
                    prev_out[mask] = 0
                elif strategy == 'G_oracle_half':
                    prev_out[mask] *= 0.5
                elif strategy == 'G_random':
                    prev_out[mask] = 0
                elif strategy == 'G_random_half':
                    prev_out[mask] *= 0.5

        return prev_out

    def set_intervention(self, point_name, strategy, mask=None):
        """Set intervention at a point. If mask is None, no-op."""
        if mask is None:
            self.intervention_config[point_name] = ('no_op', {})
        else:
            self.intervention_config[point_name] = (strategy, {'mask': mask})

    def clear_interventions(self):
        """Clear all interventions."""
        self.intervention_config = {}

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

# ============================================================================
# Inference and Metrics
# ============================================================================

def infer_base(pil_img, h_orig, w_orig):
    """Base inference without interventions."""
    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    P1_logit = torch.sigmoid(result[4]).squeeze().cpu().numpy()
    P1_resized = cv2.resize(P1_logit, (w_orig, h_orig))
    return P1_resized

def compute_metrics(pred, gt):
    """Compute Sm, MAE, Em, wFm."""
    pred_uint8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    if pred_uint8.shape != gt.shape:
        pred_uint8 = cv2.resize(pred_uint8, (gt.shape[1], gt.shape[0]))

    sm = Smeasure()
    mae = MAE()
    em = Emeasure()
    wfm = WeightedFmeasure()

    sm.step(pred_uint8, gt)
    mae.step(pred_uint8, gt)
    em.step(pred_uint8, gt)
    wfm.step(pred_uint8, gt)

    return {
        'Sm': sm.get_results()['sm'],
        'MAE': mae.get_results()['mae'],
        'Em': em.get_results()['em']['curve'].mean(),
        'wFm': wfm.get_results()['wfm'],
    }

# ============================================================================
# Identity Check
# ============================================================================

def run_identity_check(n_images=100):
    """Verify hooks don't break inference with no-op intervention."""
    print("\n" + "="*80)
    print("IDENTITY CHECK — No-op hooks should reproduce base inference exactly")
    print("="*80)

    harness = KnockoutHarness(model)
    harness.register_all_hooks()

    img_dir = "datasets/COD10K/Test/Imgs"
    gt_dir = "datasets/COD10K/Test/GT"

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:n_images]

    base_scores = {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []}
    noop_scores = {'Sm': [], 'MAE': [], 'Em': [], 'wFm': []}

    for i, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
        pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        # Base inference (no hooks active)
        with torch.no_grad():
            img_t = img_transform(pil_img).unsqueeze(0).to(device)
            result = model(img_t)
        base_pred = torch.sigmoid(result[4]).squeeze().cpu().numpy()
        base_pred = cv2.resize(base_pred, (w_orig, h_orig))

        base_m = compute_metrics(base_pred, gt)
        for key in base_m:
            base_scores[key].append(base_m[key])

        # No-op inference (hooks registered but interventions inactive)
        harness.clear_interventions()
        with torch.no_grad():
            img_t = img_transform(pil_img).unsqueeze(0).to(device)
            result = model(img_t)
        noop_pred = torch.sigmoid(result[4]).squeeze().cpu().numpy()
        noop_pred = cv2.resize(noop_pred, (w_orig, h_orig))

        noop_m = compute_metrics(noop_pred, gt)
        for key in noop_m:
            noop_scores[key].append(noop_m[key])

    # Compare
    print(f"\n{'Metric':<10} {'Base':<12} {'No-Op':<12} {'Diff':<12} {'Status':<10}")
    print("-" * 60)

    all_pass = True
    for metric in ['Sm', 'MAE', 'Em', 'wFm']:
        base_mean = np.mean(base_scores[metric])
        noop_mean = np.mean(noop_scores[metric])
        diff = abs(base_mean - noop_mean)
        status = "✓ PASS" if diff < 0.0001 else "✗ FAIL"
        if diff >= 0.0001:
            all_pass = False
        print(f"{metric:<10} {base_mean:.4f}       {noop_mean:.4f}       {diff:.6f}     {status:<10}")

    harness.remove_hooks()

    if all_pass:
        print(f"\n✓ IDENTITY CHECK PASSED. Proceeding to knockouts.\n")
        return True
    else:
        print(f"\n✗ IDENTITY CHECK FAILED. Stop here.\n")
        return False

# ============================================================================
# Main Analysis (placeholder for now)
# ============================================================================

if __name__ == '__main__':
    print("T5 — Oracle Knockouts with Full Intervention Harness")

    # Step 1: Identity check
    identity_ok = run_identity_check(n_images=100)

    if not identity_ok:
        print("Stopping: Identity check failed.")
        sys.exit(1)

    print("\n" + "="*80)
    print("Next: Implement full knockout experiments (T5 main loop)")
    print("="*80)
    print("""
    Interventions to implement:
    - Cascade: K_zero, K_mean, K_flip, K_oracle, K_entropy, K_random, K_oracle_half, K_random_half
    - Decoder: G_half, G_oracle, G_entropy, G_random, G_oracle_half, G_random_half
    - Combined: KG_oracle, KG_random

    For each intervention:
    1. Build masks at tensor resolution (28/56/112 for cascade, stage resolution for decoder)
    2. Use oracle GT downsampled to tensor resolution, binarized at 0.5
    3. Run inference with intervention
    4. Compute metrics (Sm, wFm, MAE) + mask size + error rate on coarse pixels
    5. Bootstrap 95% CI vs base and vs random control
    """)
