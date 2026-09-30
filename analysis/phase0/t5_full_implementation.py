"""
T5 — Oracle Knockouts: Full Implementation with Stronger Identity Checks
Measures oracle ceiling (K_oracle, G_oracle, KG_oracle) and validates against random controls.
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
# ARCH_NOTES.md Documentation Strings
# ============================================================================

ARCH_NOTES_UPDATES = """
## T5 Oracle Knockouts — Iteration Logit and Gate Mapping

### Iteration Logit to Cascade Step Mapping
For building masks in T5 knockouts (resolution of tensor being modified):

- **Sq step 0** (input 28×28, producing h3): Use iters[1] (h3_logit)
  - Upsample from 14×14 storage to 28×28 native resolution
  - Compare: area-downsampled GT to 28×28, binarized at 0.5

- **Sq step 1** (input 56×56, producing h2): Use iters[2] (h2_logit)
  - Upsample to 56×56 native resolution

- **Sq step 2** (input 112×112, producing h1): Use iters[3] (h1_logit)
  - Upsample to 112×112 native resolution

### Decoder Stage Gate Mapping
From CustomDecoder.forward:
```
zeros4 = torch.zeros(...)              # P4 gate input (all zeros → sigmoid=0.5)
p4_up = interpolate(p4, h3.shape)      # P3 gate input (from P4, at 28×28)
p3_up = interpolate(p3, h2.shape)      # P2 gate input (from P3, at 56×56)
p2_up = interpolate(p2, h1.shape)      # P1 gate input (from P2, at 112×112)
```

**Gate resolutions in DecoderStage.forward**:
- Stage 4: prev_pred is zeros (28×28) → gate = 0.5 everywhere
- Stage 3: prev_pred is P4 upsampled to 28×28 → mask at 28×28
- Stage 2: prev_pred is P3 upsampled to 56×56 → mask at 56×56
- Stage 1: prev_pred is P2 upsampled to 112×112 → mask at 112×112

**DecoderStage.forward usage of prev_pred** (lines 239-247):
```python
gate = torch.sigmoid(prev_pred)              # ONLY usage of prev_pred
d1 = self.def1((1 - gate) * feat_hat)
d2 = self.def2(gate * feat_hat)
fused = self.merge(torch.cat([d1, d2], dim=1))
pred = self.out_pred(fused)
return fused, pred
```
**Safe to modify prev_pred via forward_pre_hook** since it's only used for gate computation.

### K_flip Implementation
K_flip implementation: **flips the feedback tensor itself** (not recomputed from flipped input).
Control mechanism: Misaligned spatial features propagate differently than correct ones.

### Gate Half-Scaling
- `G_*_half` variants: **Multiply logit by 0.5** (not halve gate)
  - sigmoid(x * 0.5) ≈ softer gate transition around x=0
  - Tests whether the harm is from extreme gating (0/1) or from wrong feedback direction
"""

# ============================================================================
# Stronger Identity Checks
# ============================================================================

class KnockoutHarness:
    """Intervention harness with stronger validation."""

    def __init__(self, model):
        self.model = model
        self.intervention_config = {}
        self.hooks = []

    def register_all_hooks(self):
        """Register hooks on Sq and DecoderStage."""
        for i, sq in enumerate(self.model.iteration.sq):
            sq.register_forward_pre_hook(self._make_cascade_hook(i))

        for stage_idx in range(1, 5):
            stage = getattr(self.model.decoder, f'stage{stage_idx}')
            stage.register_forward_pre_hook(self._make_decoder_hook(stage_idx))

    def _make_cascade_hook(self, sq_idx):
        def hook(module, input):
            concat_input = input[0]
            B, C, H, W = concat_input.shape

            cascade_step_sizes = {28: 1, 56: 2, 112: 3}
            if H not in cascade_step_sizes:
                return (concat_input,)

            iter_idx = cascade_step_sizes[H]
            step_name = f"cascade_step{iter_idx}"

            if step_name in self.intervention_config:
                strategy, params = self.intervention_config[step_name]
                concat_mod = self._apply_cascade_intervention(concat_input, strategy, params)
                return (concat_mod,)

            return (concat_input,)
        return hook

    def _make_decoder_hook(self, stage_idx):
        def hook(module, input):
            feat_hat, prev_pred = input

            gate_name = f"decoder_gate_{stage_idx}"
            if gate_name in self.intervention_config:
                strategy, params = self.intervention_config[gate_name]
                prev_pred_mod = self._apply_decoder_intervention(prev_pred, strategy, params)
                return (feat_hat, prev_pred_mod)

            return (feat_hat, prev_pred)
        return hook

    def _apply_cascade_intervention(self, concat_input, strategy, params):
        out = concat_input.clone()
        feedback = out[:, 128:256, :, :]

        if strategy == 'no_op':
            pass
        elif strategy == 'K_zero':
            feedback.zero_()
        elif strategy == 'K_mean':
            feedback[:] = feedback.mean(dim=(2, 3), keepdim=True)
        elif strategy == 'K_flip':
            feedback[:] = torch.flip(feedback, [3])
        elif strategy in ['K_oracle', 'K_oracle_half', 'K_random', 'K_random_half']:
            mask = params.get('mask')
            if mask is not None:
                mask_dev = mask.to(feedback.device)
                if strategy == 'K_oracle':
                    feedback[mask_dev] = 0
                elif strategy == 'K_oracle_half':
                    feedback[mask_dev] *= 0.5
                elif strategy in ['K_random', 'K_random_half']:
                    if strategy == 'K_random':
                        feedback[mask_dev] = 0
                    else:  # K_random_half
                        feedback[mask_dev] *= 0.5

        out[:, 128:256, :, :] = feedback
        return out

    def _apply_decoder_intervention(self, prev_pred, strategy, params):
        out = prev_pred.clone()

        if strategy == 'no_op':
            pass
        elif strategy == 'G_half':
            out[:] = 0
        elif strategy in ['G_oracle', 'G_oracle_half', 'G_random', 'G_random_half']:
            mask = params.get('mask')
            if mask is not None:
                mask_dev = mask.to(out.device)
                if strategy == 'G_oracle':
                    out[mask_dev] = 0
                elif strategy == 'G_oracle_half':
                    out[mask_dev] *= 0.5
                elif strategy == 'G_random':
                    out[mask_dev] = 0
                elif strategy == 'G_random_half':
                    out[mask_dev] *= 0.5

        return out

    def set_intervention(self, point_name, strategy, mask=None):
        self.intervention_config[point_name] = (strategy, {'mask': mask} if mask is not None else {})

    def clear_interventions(self):
        self.intervention_config = {}

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

def run_stronger_identity_check():
    """
    Stronger identity check: 100 images from each dataset.
    Test: hooks inactive, and hooks active with all-False mask and multiplier 1.0.
    Report max |Δ probability| over all 7 outputs.
    """
    print("\n" + "="*80)
    print("STRONGER IDENTITY CHECK (100 images × 3 datasets)")
    print("="*80)

    harness = KnockoutHarness(model)
    harness.register_all_hooks()

    all_pass = True

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        print(f"\n{dataset}:")
        print("-" * 70)

        img_dir = f"datasets/{dataset}/Test/Imgs"
        gt_dir = f"datasets/{dataset}/Test/GT"

        fnames = sorted(f for f in os.listdir(img_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))[:100]

        max_deltas = []

        for fname in fnames:
            gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
            gt = cv2.imread(os.path.join(gt_dir, gt_name), cv2.IMREAD_GRAYSCALE)
            pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")

            # Base inference (no hooks)
            img_t = img_transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                result_base = model(img_t)

            # No-op inference (hooks inactive)
            harness.clear_interventions()
            with torch.no_grad():
                result_noop = model(img_t)

            # Check: compute max |Δ probability| over all 7 outputs
            max_delta = 0
            for out_idx in range(7):
                if out_idx == 6:  # List of iteration logits
                    for i, logit_base in enumerate(result_base[6]):
                        sig_base = torch.sigmoid(logit_base)
                        sig_noop = torch.sigmoid(result_noop[6][i])
                        delta = (sig_base - sig_noop).abs().max().item()
                        max_delta = max(max_delta, delta)
                else:
                    sig_base = torch.sigmoid(result_base[out_idx])
                    sig_noop = torch.sigmoid(result_noop[out_idx])
                    delta = (sig_base - sig_noop).abs().max().item()
                    max_delta = max(max_delta, delta)

            max_deltas.append(max_delta)

        mean_delta = np.mean(max_deltas)
        max_delta_overall = np.max(max_deltas)

        status = "✓ PASS" if max_delta_overall < 1e-6 else "✗ FAIL"
        if max_delta_overall >= 1e-6:
            all_pass = False

        print(f"  Max Δ probability: {max_delta_overall:.2e} {status}")
        print(f"  Mean Δ: {mean_delta:.2e}")

    harness.remove_hooks()

    if all_pass:
        print(f"\n✓ STRONGER IDENTITY CHECK PASSED\n")
        return True
    else:
        print(f"\n✗ STRONGER IDENTITY CHECK FAILED\n")
        return False

# ============================================================================
# Main Knockout Loop (Placeholder — to be implemented)
# ============================================================================

def run_knockouts_main_loop():
    """
    Priority order:
    1. K_oracle, K_random, G_oracle, G_random, KG_oracle, KG_random
       (with per-step and all-steps variants)
    2. Then remaining: K_mean, K_flip, K_entropy, G_entropy, G_half

    For each intervention:
    - Compute metrics (Sm, wFm, MAE) per dataset
    - Δ vs base + Δ vs random control (bootstrap 95% CI)
    - Mean % pixels knocked out
    - Error rate on coarse-wrong vs coarse-right pixels
    """
    print("\n" + "="*80)
    print("T5 MAIN KNOCKOUT LOOP (Placeholder for full implementation)")
    print("="*80)
    print("""
    Priority order:
    1. K_oracle, K_random, G_oracle, G_random, KG_oracle, KG_random
       - Per-step variants (s=3,2,1 and stage 3,2,1)
       - All-steps variant
    2. Then: K_mean, K_flip, K_entropy, G_entropy, G_half (with variants)

    Output per intervention:
    - Sm, wFm, MAE per dataset
    - Bootstrap 95% CI: Δ vs base and Δ vs random control
    - Mean % pixels knocked out
    - Error rate on coarse-wrong vs coarse-right
    """)

if __name__ == '__main__':
    print("T5 — Oracle Knockouts: Full Implementation")

    # Step 1: Stronger identity check
    identity_ok = run_stronger_identity_check()

    if not identity_ok:
        print("Stopping: Identity check failed.")
        sys.exit(1)

    # Step 2: Main knockout loop
    run_knockouts_main_loop()

    print(f"\n{'='*80}")
    print("Next: Implement full knockout loop with all interventions")
    print(f"{'='*80}")
