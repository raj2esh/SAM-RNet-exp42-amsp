p = "custom_arch_pvt.py"
s = open(p).read()

old_docstring = '''"""
custom_arch_pvt.py — Exp.9: PVTv2-b2 backbone (paper's Table III shows ViT/transformer
backbone beats ResNet-50 on Fbw for 2 of 3 datasets) + module_PVT's ETM (VFEPM-equivalent,
same design family as the ResNet50 version already confirmed structurally matching eq.1-2)
+ the SAME literal eq.3-5 IRM/Decoder built and tested for Exp.8 (backbone-agnostic --
only needs 4 scales of 128-channel features, doesn't care what produced them).

PVTv2-b2 pretrained weights: downloaded from the official PVT repo's GitHub release
(https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth) -- GitHub releases are
NOT blocked on this server the way huggingface.co is, so this is a genuinely pretrained
backbone, not random-init like it would have been otherwise.
"""'''
assert s.count(old_docstring) == 1
new_docstring = '''"""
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
"""'''
s = s.replace(old_docstring, new_docstring)

old_import = "from lib.pvtv2 import pvt_v2_b2"
assert s.count(old_import) == 1
new_import = "from lib.pvtv2 import pvt_v2_b3"
s = s.replace(old_import, new_import)

old_backbone = "        self.backbone = pvt_v2_b2()"
assert s.count(old_backbone) == 1
new_backbone = "        self.backbone = pvt_v2_b3()"
s = s.replace(old_backbone, new_backbone)

old_comment = "        # PVTv2-b2 stage output channels, confirmed via direct probe: 64, 128, 320, 512"
assert s.count(old_comment) == 1
new_comment = "        # PVTv2-b3 stage output channels -- confirmed identical to b2's [64,128,320,512]"
s = s.replace(old_comment, new_comment)

open(p, "w").write(s)
print("patched OK")
