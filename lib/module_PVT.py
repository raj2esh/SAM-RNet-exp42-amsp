"""ETM and GPM -- EXACT HISTORICAL RECOVERY from the author's compiled `module_PVT.pyc` /
`Network_ResNet50.pyc` bytecode (forensic Steps 1G/1H/1K of this investigation: full
`dis.dis()` disassembly + runtime forward-hook verification against the real author artifact,
not a paper-equation guess). Historical `custom_arch_pvt_exp26_original.py` (recovered
verbatim from the old server, forensic Step 2A.2) imports these two classes directly:

    from lib.module_PVT import ETM, GPM

This file reproduces that exact behavior for use without needing the original `.pyc`/`lib`
package machinery at training time.

ENGINEERING EXTRAPOLATION FLAGGED HONESTLY (not silently assumed as verified): the bytecode
disassembly (Step 1G) was empirically run and forward-hook-verified ONLY for symmetric
`ETM(C, C)` instantiations (C in {64,128,320,512}), matching the parameter counts quoted in
the forensic reports (403,333 / 1,609,477 / 10,044,805 / 25,705,477). The historically-
recovered real usage (`custom_arch_pvt_exp26_original.py`) instead instantiates ETM
ASYMMETRICALLY for 3 of 4 stages (`ETM(64,128)`, `ETM(128,128)`, `ETM(320,128)`,
`ETM(512,128)`) -- this in_channels != out_channels case was never independently disassembled
or hook-verified. The implementation below extrapolates the confirmed symmetric forward-pass
structure (ECA gate on the input -> 4 branches -> concat -> conv_cat -> +conv_res residual ->
relu) to the asymmetric case in the most structurally consistent way: the FIRST conv of each
branch (and of conv_res) performs the in_channels->out_channels projection, everything
downstream of that operates at out_channels. This is NOT independently bytecode-verified for
the asymmetric case -- flagged here, not claimed as exact recovery for those 3 instances.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv2d(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1G disassembly): Conv2d(bias=False) -> BN -> ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ECA(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1G/1H disassembly): AdaptiveAvgPool2d(1) ->
    Conv1d(1,1,kernel_size=5,padding=2,bias=False) -> Sigmoid -> elementwise multiply against
    the input. No MLP (unlike the paper's Eq.1 / current vfepm.py's mlp_gate)."""

    def __init__(self, k_size=5):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)                          # (B, C, 1, 1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # (B, 1, C)
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))  # (B, C, 1, 1)
        return x * y.expand_as(x)


class ETM(nn.Module):
    """EXACT HISTORICAL RECOVERY of the author's `module_PVT.ETM` (Steps 1G/1H: full
    dis.dis() disassembly + hook-verified forward pass against the real bytecode artifact).
    RFB-style: ECA channel gate (no MLP) + 4 parallel branches with standard (non-depthwise)
    asymmetric convs at dilation 3/5/7 + concat + conv_cat + conv_res residual. Structurally
    DIFFERENT from the paper's literal Eq.1-2 and from the current project's paper-literal
    vfepm.py -- this is the real author code, not a reconstruction from equations.

    See this file's module docstring for the one flagged extrapolation (asymmetric
    in_channels != out_channels behavior, not independently bytecode-verified)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.ECA = ECA()
        self.branch0 = BasicConv2d(in_channels, out_channels, 1)
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, (1, 3), padding=(0, 1)),
            BasicConv2d(out_channels, out_channels, (3, 1), padding=(1, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=3, dilation=3),
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, (1, 5), padding=(0, 2)),
            BasicConv2d(out_channels, out_channels, (5, 1), padding=(2, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=5, dilation=5),
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, (1, 7), padding=(0, 3)),
            BasicConv2d(out_channels, out_channels, (7, 1), padding=(3, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=7, dilation=7),
        )
        self.conv_cat = BasicConv2d(4 * out_channels, out_channels, 3, padding=1)
        self.conv_res = BasicConv2d(in_channels, out_channels, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.ECA(x)
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        return self.relu(x_cat + self.conv_res(x))


# ---------------------------------------------------------------------------------------
# GPM -- EXACT HISTORICAL RECOVERY (Step 1K disassembly). ASPP (dilation 1/6/12/18, the
# classic DeepLab rates) + CBAM (channel+spatial attention) + PAM (position self-attention)
# + prediction head. Recovered constructor default was dim_in=2048 (for the author's
# ResNet50 network); the historically-recovered custom_arch_pvt_exp26_original.py explicitly
# instantiates it as GPM(dim_in=512, dim_out=128) for the PVTv2-b3 backbone.
# ---------------------------------------------------------------------------------------

class ChannelAttentionModule(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1K): avgpool+maxpool -> shared MLP (Conv1x1,
    bias=False, reduction=16) -> sigmoid."""

    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_MLP = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // ratio, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_MLP(self.avg_pool(x))
        max_out = self.shared_MLP(self.max_pool(x))
        return self.sigmoid(avg_out + max_out) * x


class SpatialAttentionModule(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1K): avg+max over channel dim -> concat -> 7x7 conv
    -> sigmoid."""

    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = self.sigmoid(self.conv2d(torch.cat([avg_out, max_out], dim=1)))
        return out * x


class CBAM(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1K): channel attention then spatial attention."""

    def __init__(self, channels):
        super().__init__()
        self.channel_attention = ChannelAttentionModule(channels)
        self.spatial_attention = SpatialAttentionModule()

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class PAM(nn.Module):
    """EXACT HISTORICAL RECOVERY (Step 1K): DANet-style position self-attention. query/key
    reduce to channels//4, value stays full width, learnable scalar gamma (here folded into
    the conv weights via standard init since GPM's forward always applies PAM unconditionally
    -- see the disassembled forward: `result = self.out(self.pam(result1))`)."""

    def __init__(self, channels):
        super().__init__()
        self.query_conv = nn.Conv2d(channels, channels // 4, 1)
        self.key_conv = nn.Conv2d(channels, channels // 4, 1)
        self.value_conv = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        q = self.query_conv(x).view(B, -1, N).permute(0, 2, 1)   # (B,N,C/4)
        k = self.key_conv(x).view(B, -1, N)                       # (B,C/4,N)
        attn = self.softmax(torch.bmm(q, k))                       # (B,N,N)
        v = self.value_conv(x).view(B, C, N)                       # (B,C,N)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


class GPM(nn.Module):
    """EXACT HISTORICAL RECOVERY of the author's `module_PVT.GPM` / `Network_ResNet50.GPM`
    (Step 1K: full dis.dis() disassembly + hook-verified forward pass)."""

    def __init__(self, dim_in=2048, dim_out=128, rate=1, bn_mom=0.1):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom), nn.ReLU(inplace=True))
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom), nn.ReLU(inplace=True))
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom), nn.ReLU(inplace=True))
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)

        self.cbam = CBAM(dim_out * 5)
        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out * 2, 1, bias=True),
            nn.BatchNorm2d(dim_out * 2, momentum=bn_mom), nn.ReLU(inplace=True))
        self.pam = PAM(dim_out * 2)
        self.out = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out // 2, 3, padding=1, bias=True),
            nn.BatchNorm2d(dim_out // 2, momentum=bn_mom),
            nn.PReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(dim_out // 2, 1, 1, bias=True),
        )

    def forward(self, x):
        b, c, row, col = x.size()
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)

        global_feature = x.mean(2, keepdim=True).mean(3, keepdim=True)
        global_feature = self.branch5_relu(self.branch5_bn(self.branch5_conv(global_feature)))
        global_feature = F.interpolate(global_feature, (row, col), mode='bilinear', align_corners=True)

        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        cbamaspp = self.cbam(feature_cat)
        result1 = self.conv_cat(cbamaspp)
        result = self.out(self.pam(result1))
        return result
