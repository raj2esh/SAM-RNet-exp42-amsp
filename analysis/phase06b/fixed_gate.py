"""
Phase 0.6b -- fixed-strength reliability gates. Identical to Phase 0.6 FT-A / FT-E except the gate
strength is fixed at 1 (no beta): rho = r, i.e. g_tilde = r * g + (1 - r) * 0.5.
  FT-Af: r = Phase 0.5 reliability heads (detached before the gate; heads still trained by L_rel)
  FT-Ef: r = 1 - u(sigmoid(P_prev))
Built by patching analysis/phase06/trust_decoder.py's builder at import time (no existing file edited).
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'phase06'))

import trust_decoder as td  # noqa: E402

ARM_MAP = {'FT-Af': 'FT-A', 'FT-Ef': 'FT-E'}  # fixed arm -> Phase 0.6 arm it mirrors


class FixedTrustDecoder(td.TrustDecoder):
    def __init__(self, orig_decoder, arm):
        super().__init__(orig_decoder, arm)
        self.betas = nn.ParameterDict()   # no gate-strength parameter

    def gamma(self, k):
        return torch.ones(())             # logged as 1.0 (fixed)

    def _rho(self, k, d_k, p_k, size):
        if self.arm == 'FT-A':
            r = self.heads(k, d_k, p_k)
        else:
            r = 1 - td.u_entropy(torch.sigmoid(p_k.detach()))
        self.cache[k] = (d_k, p_k, r)
        return F.interpolate(r.detach(), size=size, mode='bilinear', align_corners=False)   # rho = r


_orig_build = td.build_model


def build_model_fixed(arm, load_exp42=True, load_heads=True, pretrained_path=None):
    """Called with the Phase 0.6 arm names 'FT-A' / 'FT-E' (see ARM_MAP); FT0 unchanged."""
    if arm == 'FT0':
        return _orig_build(arm, load_exp42, load_heads, pretrained_path)
    model = _orig_build('FT0', load_exp42, load_heads, pretrained_path)
    model.decoder = FixedTrustDecoder(model.decoder, arm)
    if arm == 'FT-A' and load_heads:
        model.decoder.heads.load_state_dict(torch.load(td.HEADS, map_location='cpu'), strict=True)
    return model


def install():
    td.build_model = build_model_fixed
