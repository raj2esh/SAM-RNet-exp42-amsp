"""
Phase 0.6 -- reliability-tempered decoder gates for Exp.42 (CustomSAMRNetPVT), built without
editing existing files: the model's `decoder` (CustomDecoder) is replaced by TrustDecoder, which
owns the *same* four DecoderStage modules (state_dict keys decoder.stage{1..4}.* unchanged) and
re-implements DecoderStage.forward (custom_arch.py:238-247) with the gate tempered:

    g       = sigmoid(prev_pred)                    # custom_arch.py:242, at gate resolution
    r       = reliability of the previous stage, bilinearly upsampled to g's resolution, detached
    gamma_k = sigmoid(beta_k), beta_k init -4       # (prompt specified clamp(beta_k, 0, 1), beta_k init 0;
                                                    #  changed -- see results/phase06/NOTES.md)
    rho     = 1 - gamma_k * (1 - r)
    g_tilde = rho * g + (1 - rho) * 0.5

Applied to the gates of stages 3, 2, 1 (driven by P4, P3, P2). Stage 4's gate (zeros input) is
unchanged. Arms: FT-A (r from the three Phase 0.5 reliability heads), FT-E (r = 1 - u(sigmoid(P))).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis', 'phase05'))

from custom_arch_pvt import CustomSAMRNetPVT  # noqa: E402
from p05_common import Heads, u_entropy       # noqa: E402  (Phase 0.5 head definition, reused)

CKPT = os.path.join(REPO, 'snapshots/SAM_RNet_Exp42/Net_epoch_best.pth')
HEADS = os.path.join(REPO, 'results/phase05/heads.pth')
ARMS = ('FT0', 'FT-A', 'FT-E')
SRC_STAGES = (4, 3, 2)        # P_k that drives a gate
GATED = {4: 3, 3: 2, 2: 1}    # P_k drives the gate of stage GATED[k]
BETA_INIT = -4.0              # gamma_k = sigmoid(beta_k) = 0.018 at init


def stage_forward(stage, feat_hat, prev_pred, rho=None):
    """DecoderStage.forward (custom_arch.py:238-247) with optional tempered gate."""
    gate = torch.sigmoid(prev_pred)
    if rho is not None:
        gate = rho * gate + (1 - rho) * 0.5
    d1 = stage.def1((1 - gate) * feat_hat)
    d2 = stage.def2(gate * feat_hat)
    fused = stage.merge(torch.cat([d1, d2], dim=1))
    pred = stage.out_pred(fused)
    return fused, pred


class TrustDecoder(nn.Module):
    def __init__(self, orig_decoder, arm):
        super().__init__()
        assert arm in ('FT-A', 'FT-E')
        self.arm = arm
        self.stage4 = orig_decoder.stage4
        self.stage3 = orig_decoder.stage3
        self.stage2 = orig_decoder.stage2
        self.stage1 = orig_decoder.stage1
        self.betas = nn.ParameterDict({str(k): nn.Parameter(torch.full((), BETA_INIT)) for k in SRC_STAGES})
        self.gamma_override = None   # debug only: a float forces gamma_k to that value (identity check)
        self.heads = Heads() if arm == 'FT-A' else None
        self.cache = {}

    def gamma(self, k):
        if self.gamma_override is not None:
            return torch.full_like(self.betas[str(k)], self.gamma_override)
        return torch.sigmoid(self.betas[str(k)])

    def _rho(self, k, d_k, p_k, size):
        if self.arm == 'FT-A':
            r = self.heads(k, d_k, p_k)                      # head detaches its own inputs
        else:
            r = 1 - u_entropy(torch.sigmoid(p_k.detach()))
        self.cache[k] = (d_k, p_k, r)                        # r keeps grad (FT-A) for L_rel
        r_up = F.interpolate(r.detach(), size=size, mode='bilinear', align_corners=False)
        return 1 - self.gamma(k) * (1 - r_up)

    def forward(self, h1, h2, h3, h4):
        self.cache = {}
        zeros4 = torch.zeros(h4.shape[0], 1, *h4.shape[-2:], device=h4.device, dtype=h4.dtype)
        f4, p4 = stage_forward(self.stage4, h4, zeros4)

        p4_up = F.interpolate(p4, size=h3.shape[-2:], mode='bilinear', align_corners=False)
        f3, p3 = stage_forward(self.stage3, h3, p4_up, self._rho(4, f4, p4, h3.shape[-2:]))

        p3_up = F.interpolate(p3, size=h2.shape[-2:], mode='bilinear', align_corners=False)
        f2, p2 = stage_forward(self.stage2, h2, p3_up, self._rho(3, f3, p3, h2.shape[-2:]))

        p2_up = F.interpolate(p2, size=h1.shape[-2:], mode='bilinear', align_corners=False)
        _, p1 = stage_forward(self.stage1, h1, p2_up, self._rho(2, f2, p2, h1.shape[-2:]))

        return p1, p2, p3, p4


def build_model(arm, load_exp42=True, load_heads=True, pretrained_path=None):
    """FT0: plain Exp.42 model. FT-A / FT-E: Exp.42 with decoder replaced by TrustDecoder.
    Exp.42 weights loaded strict=True *before* the decoder swap; FT-A heads loaded strict=True
    from results/phase05/heads.pth."""
    assert arm in ARMS
    model = CustomSAMRNetPVT(pretrained_path=pretrained_path, channels=128)
    if load_exp42:
        sd = torch.load(CKPT, map_location='cpu')
        model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
    if arm != 'FT0':
        model.decoder = TrustDecoder(model.decoder, arm)
        if arm == 'FT-A' and load_heads:
            model.decoder.heads.load_state_dict(torch.load(HEADS, map_location='cpu'), strict=True)
    return model


def param_groups(model, arm):
    """(exp42_params, beta_params, head_params) by identity."""
    betas, heads = [], []
    if arm != 'FT0':
        betas = list(model.decoder.betas.parameters())
        if arm == 'FT-A':
            heads = list(model.decoder.heads.parameters())
    special = {id(p) for p in betas + heads}
    exp42 = [p for p in model.parameters() if id(p) not in special]
    return exp42, betas, heads
