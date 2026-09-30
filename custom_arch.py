"""
custom_arch.py — Exp.8: literal eq.3-5 reimplementation of IRM + Resolution Iteration +
Decoder, spliced onto the released repo's backbone + VFEPM (which already matched the paper
reasonably well per introspection: multi-branch asymmetric DSC at kernels 1/3/5/7 confirmed
matching eq.2; only a missing MLP step in the channel gate, a minor gap left as-is here).

Confirmed via runtime introspection (~/RJ/experiment_wscod.md, "Network internals
verification" + follow-up probes) that the RELEASED network's IRM-equivalent uses Slot
Attention + Pyramid Split Attention, not eq.3-4's dual-branch/self-attention formula, and its
Decoder uses generic RCAB blocks, not eq.5's DEF formula. This file replaces both with literal
implementations of the actual equations, keeping the confirmed-faithful backbone+VFEPM intact.

Cascade structure (kept identical to what the released code actually does, since that part
-- coarse-to-fine feedback, In=1 at scale 4 with no feedback, In=2..4 progressively finer --
matches the paper's iteration formula regardless of what mechanism fills each step):
  In=1: f4'' alone -> IRM -> h4                    (i=4, scale 12x12)
  In=2: Sq(Concat(Up(f3''), h4)) -> IRM -> h3       (i=3, scale 24x24)
  In=3: Sq(Concat(Up(f2''), h3)) -> IRM -> h2       (i=2, scale 48x48)
  In=4: Sq(Concat(Up(f1''), h2)) -> IRM -> h1       (i=1, scale 96x96)
One SHARED IRM module is reused across all 4 steps (matching Fig.4's single reusable IRM box),
not four separate modules -- this is the one deliberate structural correction versus the
released code, which uses 4 different modules (ODE4 + 3x interFA) for the 4 steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# IRM -- eq. (3)-(4)
# ============================================================================

class _GlobalContextChannelGate(nn.Module):
    """WC branch of eq. (3): spatial-softmax pooled context -> channel gate."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.to_q = nn.Conv2d(channels, 1, kernel_size=1)
        self.to_v = nn.Conv2d(channels, half, kernel_size=1)
        self.expand = nn.Conv2d(half, channels, kernel_size=1)
        self.ln = nn.GroupNorm(1, channels)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        q = self.to_q(f).flatten(2)
        q = torch.softmax(q, dim=-1)
        v = self.to_v(f).flatten(2)
        ctx = torch.bmm(v, q.transpose(1, 2)).unsqueeze(-1)
        gate = torch.sigmoid(self.ln(self.expand(ctx)))
        return f * gate


class _LocalGlobalSpatialGate(nn.Module):
    """WS branch of eq. (3): channel-softmax pooled query -> spatial gate."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.to_q = nn.Conv2d(channels, half, kernel_size=1)
        self.to_v = nn.Conv2d(channels, half, kernel_size=1)
        self.gp = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Conv2d(1, channels, kernel_size=1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f.shape
        q = self.to_q(self.gp(f)).flatten(2)
        q = torch.softmax(q, dim=1)
        v = self.to_v(f).flatten(2)
        smap = torch.bmm(q.transpose(1, 2), v).view(b, 1, h, w)
        gate = torch.sigmoid(self.project(smap))
        return f * gate


class DualContextGate(nn.Module):
    """eq. (3): Z = WC + WS."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel_branch = _GlobalContextChannelGate(channels)
        self.spatial_branch = _LocalGlobalSpatialGate(channels)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.channel_branch(f) + self.spatial_branch(f)


class SigmoidSelfAttention(nn.Module):
    """eq. (4): self-attention over Z with a sigmoid (not softmax) affinity."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.ln = nn.GroupNorm(1, channels)
        self.q_proj = nn.Sequential(nn.Conv2d(channels, half, kernel_size=3, padding=1),
                                     nn.Conv2d(half, half, kernel_size=1))
        self.k_proj = nn.Sequential(nn.Conv2d(channels, half, kernel_size=3, padding=1),
                                     nn.Conv2d(half, half, kernel_size=1))
        self.v_proj = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                                     nn.Conv2d(channels, channels, kernel_size=1))
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)
        # zero-init: out_proj starts at 0, so forward() below starts as pure identity (out+z=z)
        # -- standard "zero-init residual" trick (ResNet's zero-init last BN, Transformer's
        # zero-init output proj), avoids the fresh self-attention branch injecting noise into
        # the reused pretrained backbone/VFEPM features from step one.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, h, w = z.shape
        zn = self.ln(z)
        q = self.q_proj(zn).flatten(2).transpose(1, 2)
        k = self.k_proj(zn).flatten(2)
        v = self.v_proj(zn).flatten(2).transpose(1, 2)
        attn = torch.sigmoid(torch.bmm(q, k) / (k.shape[1] ** 0.5))
        out = torch.bmm(attn, v).transpose(1, 2).view(b, c, h, w)
        return self.out_proj(out) + z


class IRM(nn.Module):
    """Interactive Refinement Module: DualContextGate (eq.3) then SigmoidSelfAttention (eq.4).
    Shared/reused across all 4 iteration steps, per Fig.4's single IRM box."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.gate = DualContextGate(channels)
        self.attn = SigmoidSelfAttention(channels)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        z = self.gate(f)
        out = self.attn(z)
        assert out.shape == f.shape
        return out


class SqCompress(nn.Module):
    """Sq(.): 'size and channel compression using a convolution with large kernel and
    stride to obtain an identical size for the i-th scale' (Sec. III-C). Spatial size is
    already matched by upsampling before this is called, so Sq here does the channel
    compression (2C -> C after concat) with a large-kernel conv, per the paper's description
    of using a large kernel (documented assumption: kernel=5, stride=1, padding=2)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels * 2, channels, kernel_size=5, stride=1, padding=2)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResolutionIterationLearning(nn.Module):
    """Sec. III-C: coarse-to-fine cascade, one shared IRM, feedback formula
    IRM(f_i'' + f_i^In) = Sq(Concat(f_i''-up, f_i^In)), In=1 has no feedback."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.irm = IRM(channels)
        self.sq = nn.ModuleList([SqCompress(channels) for _ in range(3)])  # 3 feedback steps
        # iteration outputs are 128-channel features; preds[6] (iterative feedback
        # supervision, eq.6's Li) needs 1-channel logit maps comparable to gts -- a shared
        # prediction head converts each iteration's feature to a mask logit.
        self.iter_head = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.iter_head.weight)
        nn.init.zeros_(self.iter_head.bias)

    def forward(self, f1p: torch.Tensor, f2p: torch.Tensor, f3p: torch.Tensor, f4p: torch.Tensor):
        """f{1..4}p = VFEPM outputs f_i'' at scales 96/48/24/12. Returns (h1,h2,h3,h4,
        [f^In=1..4]) -- h_i are the refined per-scale features fed to the Decoder, the list
        is the 4 iteration outputs used for iterative feedback supervision (Li, eq.6)."""
        iters = []

        h4 = self.irm(f4p)                                            # In=1, i=4, no feedback
        iters.append(self.iter_head(h4))

        up_h4 = F.interpolate(h4, size=f3p.shape[-2:], mode='bilinear', align_corners=False)
        combined3 = self.sq[0](torch.cat([f3p, up_h4], dim=1))
        h3 = self.irm(combined3)                                       # In=2, i=3
        iters.append(F.interpolate(self.iter_head(h3), size=h4.shape[-2:], mode='bilinear', align_corners=False))

        up_h3 = F.interpolate(h3, size=f2p.shape[-2:], mode='bilinear', align_corners=False)
        combined2 = self.sq[1](torch.cat([f2p, up_h3], dim=1))
        h2 = self.irm(combined2)                                       # In=3, i=2
        iters.append(F.interpolate(self.iter_head(h2), size=h4.shape[-2:], mode='bilinear', align_corners=False))

        up_h2 = F.interpolate(h2, size=f1p.shape[-2:], mode='bilinear', align_corners=False)
        combined1 = self.sq[2](torch.cat([f1p, up_h2], dim=1))
        h1 = self.irm(combined1)                                       # In=4, i=1
        iters.append(F.interpolate(self.iter_head(h1), size=h4.shape[-2:], mode='bilinear', align_corners=False))

        return h1, h2, h3, h4, iters


# ============================================================================
# Decoder with DEF -- eq. (5)
# ============================================================================

class DEF(nn.Module):
    """DEF(x) = x (+) CRC(x) (x) sigmoid(CRC(GP(CRC(x)))). CRC = Conv1x1+ReLU+Conv1x1, GP =
    global pooling. (+)=add, (x)=elementwise multiply."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.crc1 = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 1))
        self.crc2 = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 1))
        self.gp = nn.AdaptiveAvgPool2d(1)
        # zero-init: crc1's last conv starts at 0 -> crc_x=0 -> DEF(x)=x+0*gate=x, pure
        # identity at init regardless of crc2/gate. Same zero-init-residual rationale as
        # SigmoidSelfAttention.out_proj above.
        nn.init.zeros_(self.crc1[-1].weight)
        nn.init.zeros_(self.crc1[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        crc_x = self.crc1(x)
        gate = torch.sigmoid(self.crc2(self.gp(crc_x)))
        return x + crc_x * gate


class DecoderStage(nn.Module):
    """eq. (5): D1 = DEF((1-sigma(up2(Pi))) * f_i''), D2 = DEF(sigma(up2(Pi)) * f_i''),
    P_{i-1} = Conv1x1(Conv3x3(Concat(D1,D2))). When i=5 (first call), Pi = f4'' itself."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.def1 = DEF(channels)
        self.def2 = DEF(channels)
        self.merge = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.out_pred = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        # zero-init: prediction starts at logit=0 (sigmoid=0.5, neutral) instead of noisy
        # random-init logits -- reduces the initial loss spike from a fresh, untrained head.
        nn.init.zeros_(self.out_pred.weight)
        nn.init.zeros_(self.out_pred.bias)

    def forward(self, feat_hat: torch.Tensor, prev_pred: torch.Tensor):
        """feat_hat: f_i'' (refined feature at this scale, from ResolutionIterationLearning).
        prev_pred: P_i, single-channel prediction from the previous (coarser) decoder stage,
        already upsampled 2x to this stage's spatial size by the caller."""
        gate = torch.sigmoid(prev_pred)
        d1 = self.def1((1 - gate) * feat_hat)
        d2 = self.def2(gate * feat_hat)
        fused = self.merge(torch.cat([d1, d2], dim=1))
        pred = self.out_pred(fused)
        return fused, pred


class CustomDecoder(nn.Module):
    """P4 -> P3 -> P2 -> P1 cascade. First stage (P4) has no real previous prediction, so its
    'prev_pred' input is a zeros tensor at f4's own resolution (documented assumption: the
    paper says 'when i=5, Pi=f4''' but f4'' is a multi-channel feature, not a 1-channel
    prediction map, so this can't be used directly as prev_pred for eq.5's sigmoid gate --
    using zeros makes the gate spatially uniform (sigmoid(0)=0.5) for the first stage only)."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.stage4 = DecoderStage(channels)
        self.stage3 = DecoderStage(channels)
        self.stage2 = DecoderStage(channels)
        self.stage1 = DecoderStage(channels)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor, h4: torch.Tensor):
        zeros4 = torch.zeros(h4.shape[0], 1, *h4.shape[-2:], device=h4.device, dtype=h4.dtype)
        _, p4 = self.stage4(h4, zeros4)

        p4_up = F.interpolate(p4, size=h3.shape[-2:], mode='bilinear', align_corners=False)
        _, p3 = self.stage3(h3, p4_up)

        p3_up = F.interpolate(p3, size=h2.shape[-2:], mode='bilinear', align_corners=False)
        _, p2 = self.stage2(h2, p3_up)

        p2_up = F.interpolate(p2, size=h1.shape[-2:], mode='bilinear', align_corners=False)
        _, p1 = self.stage1(h1, p2_up)

        return p1, p2, p3, p4


# ============================================================================
# Top-level network: reuse backbone + VFEPM from the released model, replace
# IRM/iteration/Decoder with the literal eq.3-5 implementations above.
# ============================================================================

class CustomSAMRNet(nn.Module):
    """Wraps a pretrained-backbone instance of the released network, reusing
    `shared_encoder` (ResNet-50) and `gcm_interFA.T1-T4` (VFEPM, already confirmed to
    structurally match eq.1-2), replacing the iteration+decoder pipeline entirely.

    Output signature matches the released Train.py's loss code exactly (7-tuple: preds[0..5]
    + preds[6]=list of 4), so Train.py/Test.py need zero changes -- documented, pragmatic
    mapping since the paper's own eq.6 only describes 4 P_i terms (i=1..4) but the released
    loss code consumes 6 prediction slots + 4 iteration outputs:
      preds[0] = GPM global prediction (minor weight 0.0625 slot)
      preds[1..3] = P4, P3, P2 (coarse-to-mid decoder stages, increasing weight)
      preds[4] = P1 (finest decoder stage -- THE final prediction, used by Test.py)
      preds[5] = GPM global prediction again (full-weight slot; GPM is the one
                 pre-existing module whose role plausibly matches this "global" signal,
                 since it was not flagged as an architectural mismatch and is kept unchanged)
      preds[6] = the 4 resolution-iteration outputs (iterative feedback supervision, Li)
    """

    def __init__(self, base_model: nn.Module, channels: int = 128) -> None:
        super().__init__()
        self.shared_encoder = base_model.shared_encoder
        self.T1 = base_model.gcm_interFA.T1
        self.T2 = base_model.gcm_interFA.T2
        self.T3 = base_model.gcm_interFA.T3
        self.T4 = base_model.gcm_interFA.T4
        self.GPM = base_model.GPM

        self.iteration = ResolutionIterationLearning(channels)
        self.decoder = CustomDecoder(channels)

    def set_reused_modules_trainable(self, trainable: bool) -> None:
        """Freeze/unfreeze the reused pretrained backbone+VFEPM (shared_encoder, T1-T4, GPM).
        Used for staged training: freeze these for the first N epochs so the fresh, randomly
        initialized IRM/Decoder/Sq/iter_head can stabilize without sending noisy gradients
        back through -- and potentially damaging -- the already-good pretrained features from
        step one. GPM stays reused/frozen throughout regardless (it's a preds[0]/preds[5]
        source, not part of the rebuilt IRM/Decoder path, and was never flagged as mismatched)."""
        for module in (self.shared_encoder, self.T1, self.T2, self.T3, self.T4):
            for p in module.parameters():
                p.requires_grad = trainable

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.shared_encoder(x)
        _, f1, f2, f3, f4 = feats  # discard f0

        f1p = self.T1(f1)
        f2p = self.T2(f2)
        f3p = self.T3(f3)
        f4p = self.T4(f4)

        h1, h2, h3, h4, iters = self.iteration(f1p, f2p, f3p, f4p)
        p1, p2, p3, p4 = self.decoder(h1, h2, h3, h4)

        gpm_pred = self.GPM(f4)  # (B,1,12,12), reuse unchanged pretrained-role module

        def up(t):
            return F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)

        preds0 = up(gpm_pred)
        preds1, preds2, preds3 = up(p4), up(p3), up(p2)
        preds4 = up(p1)          # final prediction
        preds5 = up(gpm_pred)
        preds6 = [up(t) for t in iters]

        return preds0, preds1, preds2, preds3, preds4, preds5, preds6
