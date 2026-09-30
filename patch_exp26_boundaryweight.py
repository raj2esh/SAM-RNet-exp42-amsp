path = "Train.py"
with open(path) as f:
    src = f.read()

# --- 1. add a standalone boundary-density weight function, matching the paper's own eq.6
# omega term exactly (the same formula structure_loss already computes inline, extracted
# here so it can be reused for the Two-Tier pseudo-label weight too) ---
old_anchor_marker = "from spa_losses import build_tier_masks_gpu, masked_bce_iou, compute_boundary_band, masked_boundary_loss, make_strong_aug, update_teacher, phase4_consistency_weight"
new_anchor_marker = """from spa_losses import build_tier_masks_gpu, masked_bce_iou, compute_boundary_band, masked_boundary_loss, make_strong_aug, update_teacher, phase4_consistency_weight


def boundary_density_weight(mask):
    \"\"\"Exp.26: the paper's own eq.6 boundary-density weight omega = 1 + 5*|avgpool(M)-M|
    (identical formula already used inline in structure_loss, extracted standalone here).
    Applied to the pseudo-label term only (the term analogous to the paper's mask-supervised
    L_g), which uses `gts` (the fused SAM/relabel pseudo-mask) as M -- the anchor term (direct
    scribble supervision) is this investigation's own addition beyond the paper's loss and is
    left unchanged. Dropped when Exp.13 built the Two-Tier Confidence Loss in favor of
    tier/confidence weighting alone; never reinstated since -- see experiment_wscod.md,
    Phase 2's own note that this was 'a real loss of raw supervision density.'\"\"\"
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)"""
assert old_anchor_marker in src, "expected spa_losses import line not found"
src = src.replace(old_anchor_marker, new_anchor_marker, 1)

# --- 2. fold it into the existing pseudo_weight (Tier 2), multiplicatively -- reuses the
# exact same masked_bce_iou call sites, no new loss-composition code needed ---
old_weight = "pseudo_weight = M_pseudo * conf  # Tier 2: non-anchor region, SAM-confidence-weighted"
new_weight = ("pseudo_weight = M_pseudo * conf * boundary_density_weight(gts)  "
              "# Tier 2: non-anchor region, SAM-confidence-weighted, + paper's eq.6 boundary-density weight (Exp.26)")
assert old_weight in src, "expected pseudo_weight line not found"
src = src.replace(old_weight, new_weight, 1)

with open(path, "w") as f:
    f.write(src)
print("Patched Train.py: added boundary_density_weight() (paper's eq.6 omega term) and "
      "folded it multiplicatively into pseudo_weight (Tier 2 / SAM-pseudo-label loss weight)")
