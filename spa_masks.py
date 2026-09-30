"""
spa_masks.py -- SPA-Net (Scribble-Persistent Anchor Network) mask utilities.

Implements the Two-Tier Confidence Loss's mask machinery exactly as specified:
  M_scribble = dilate(scribble_fg_stroke U scribble_bg_stroke, radius=3px)
  M_pseudo   = 1 - M_scribble
  scribble_label: 1 where scribble==1 (fg), 0 where scribble==2 (bg); undefined
    outside the stroke but irrelevant there since M_scribble masks it out anyway.

Scribble encoding (confirmed empirically, 2026-07-14): 0=unlabeled, 1=fg, 2=bg.
"""
import numpy as np
import cv2
import torch

SCRIBBLE_FG = 1
SCRIBBLE_BG = 2
DILATE_RADIUS = 3  # px, fixed constant per spec


def compute_scribble_masks(scribble, dilate_radius=DILATE_RADIUS):
    """scribble: (H,W) uint8/int array with values in {0,1,2}.
    Returns (M_scribble, scribble_label, M_pseudo), each (H,W) float32 in [0,1]
    (M_scribble/M_pseudo are hard 0/1 masks; scribble_label is 0/1, only meaningful
    where M_scribble==1)."""
    fg = (scribble == SCRIBBLE_FG).astype(np.uint8)
    bg = (scribble == SCRIBBLE_BG).astype(np.uint8)
    stroke = np.clip(fg + bg, 0, 1)

    if dilate_radius > 0:
        ksize = 2 * dilate_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        M_scribble = cv2.dilate(stroke, kernel, iterations=1)
        # dilate fg/bg separately too, so a dilated fg pixel doesn't get mislabeled
        # if it overlaps a dilated bg region (rare at radius=3 but checked for safety)
        fg_dilated = cv2.dilate(fg, kernel, iterations=1)
        bg_dilated = cv2.dilate(bg, kernel, iterations=1)
    else:
        M_scribble = stroke
        fg_dilated = fg
        bg_dilated = bg

    # where both dilated fg and bg overlap (possible if strokes are close together),
    # prefer whichever original (undilated) label was nearer -- approximate via
    # a small distance transform tie-break; in practice this is a tiny fraction of
    # pixels given strokes are normally well-separated.
    overlap = (fg_dilated == 1) & (bg_dilated == 1)
    if overlap.any():
        dist_fg = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 3)
        dist_bg = cv2.distanceTransform(1 - bg, cv2.DIST_L2, 3)
        fg_dilated = fg_dilated.copy()
        fg_dilated[overlap] = (dist_fg[overlap] <= dist_bg[overlap]).astype(np.uint8)
        bg_dilated = bg_dilated.copy()
        bg_dilated[overlap] = 1 - fg_dilated[overlap]

    scribble_label = fg_dilated.astype(np.float32)  # 1 where fg-anchored, 0 elsewhere
    M_scribble = M_scribble.astype(np.float32)
    M_pseudo = 1.0 - M_scribble
    return M_scribble, scribble_label, M_pseudo


def confidence_from_soft_fusion(soft):
    """soft: (H,W) float32 in [0,1], SAM's score-weighted candidate-mask fusion
    BEFORE thresholding. conf = |2*soft - 1|: 0 at the maximally-uncertain 50/50
    split point, 1 where all high-weight candidates agree (soft near 0 or 1).
    This is a deterministic function of SAM's own already-computed candidate
    masks/scores -- not a new learned or hand-tuned model."""
    return np.abs(2.0 * soft - 1.0).astype(np.float32)


def to_tensor_batch(np_array_list, device):
    """Stack a list of (H,W) numpy arrays (already resized to a common size by the
    caller) into a (B,1,H,W) float tensor on the given device."""
    arr = np.stack(np_array_list, axis=0).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(1).to(device)
