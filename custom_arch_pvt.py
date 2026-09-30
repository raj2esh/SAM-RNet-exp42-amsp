"""
custom_arch_pvt.py — Exp.16: PVTv2-b3 backbone (scaled up from Exp.9/Phase4's PVTv2-b2 --
backbone capacity was the single biggest lever of the whole investigation by a wide margin,
and every architectural addition ON TOP of an already-tuned recipe since then (SAA, Phase
5a/5b) has failed to improve on it even after fixing real mechanistic flaws -- so this scales
the ONE thing already proven to work, rather than adding more decoder-side machinery)
+ module_PVT's ETM (VFEPM-equivalent) + the literal eq.3-5 IRM/Decoder from Exp.8
(backbone-agnostic -- only needs 4 scales of 128-channel features, doesn't care what produced
them; confirmed b3 keeps the same [64,128,320,512] stage channel/resolution interface as b2,
so no downstream changes needed).

PVTv2-b3 pretrained weights: downloaded from the official PVT repo's GitHub release
(https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b3.pth), same source pattern as
b2 (GitHub Releases isn't blocked on this server, unlike huggingface.co) -- confirmed
genuinely pretrained (0 missing keys, 2 unexpected [head.weight/bias, the discarded
ImageNet classifier head], weight std 0.053 vs a fresh random-init model's 0.025).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.pvtv2 import pvt_v2_b3
from lib.module_PVT import ETM, GPM
from custom_arch import ResolutionIterationLearning, CustomDecoder


class CustomSAMRNetPVT(nn.Module):
    """Same output signature as Exp.8's CustomSAMRNet (7-tuple matching Train.py's loss
    code): preds[0]=GPM, preds[1..3]=P4/P3/P2, preds[4]=P1 (final), preds[5]=GPM, preds[6]=
    list of 4 iteration outputs. See custom_arch.py's CustomSAMRNet docstring for the full
    rationale on this mapping (paper's eq.6 only describes 4 P_i terms; the extra slots are
    a pragmatic, documented choice, not paper-derived)."""

    def __init__(self, pretrained_path: str | None = None, channels: int = 128) -> None:
        super().__init__()
        self.backbone = pvt_v2_b3()
        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu")
            missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
            print(f"[pvt] loaded pretrained backbone: {len(missing)} missing, {len(unexpected)} unexpected keys")

        # PVTv2-b3 stage output channels -- confirmed identical to b2's [64,128,320,512]
        in_channels = [64, 128, 320, 512]
        self.T1 = ETM(in_channels[0], channels)
        self.T2 = ETM(in_channels[1], channels)
        self.T3 = ETM(in_channels[2], channels)
        self.T4 = ETM(in_channels[3], channels)

        # GPM has no ResNet50-pretrained instance to reuse here (different backbone channel
        # count, 512 not 2048) -- random init, documented, same as every other new module.
        self.GPM = GPM(dim_in=in_channels[3], dim_out=channels)

        self.iteration = ResolutionIterationLearning(channels)
        self.decoder = CustomDecoder(channels)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Staged-training control, same rationale as Exp.8's set_reused_modules_trainable:
        freeze the pretrained backbone for the first N epochs so the fresh VFEPM/IRM/Decoder
        modules (ALL of them are fresh here, not just IRM/Decoder like Exp.8 -- ETM/GPM are
        also randomly initialized since they can't reuse ResNet50-shaped pretrained weights)
        can stabilize without damaging the pretrained backbone via noisy early gradients."""
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.backbone(x)  # list of 4: [64@96,128@48,320@24,512@12]
        f1, f2, f3, f4 = feats

        f1p = self.T1(f1)
        f2p = self.T2(f2)
        f3p = self.T3(f3)
        f4p = self.T4(f4)

        h1, h2, h3, h4, iters = self.iteration(f1p, f2p, f3p, f4p)
        p1, p2, p3, p4 = self.decoder(h1, h2, h3, h4)

        gpm_pred = self.GPM(f4)

        def up(t):
            return F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)

        preds0 = up(gpm_pred)
        preds1, preds2, preds3 = up(p4), up(p3), up(p2)
        preds4 = up(p1)
        preds5 = up(gpm_pred)
        preds6 = [up(t) for t in iters]

        return preds0, preds1, preds2, preds3, preds4, preds5, preds6
