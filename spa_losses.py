"""
spa_losses.py -- SPA-Net (Exp.13) Two-Tier Confidence Loss, GPU-batch versions of the
mask machinery in spa_masks.py (that module works on single-image numpy arrays for data
prep / smoke testing; this one works on (B,1,H,W) GPU tensors during training).

Scribble tensor convention, as produced by utils/data_val.py's dataset classes (confirmed
by reading the actual transform code): -1 = unlabeled, 0 = background, 1 = foreground.
"""
import torch
import torch.nn.functional as F
import torchvision.transforms as T


def gpu_dilate(mask, radius):
    """mask: (B,1,H,W) binary float tensor. Square-structuring-element dilation via
    max_pool2d (the standard GPU trick) -- functionally near-identical to spa_masks.py's
    cv2.MORPH_ELLIPSE dilation at radius=3, avoids a CPU round-trip every batch."""
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)


def build_tier_masks_gpu(scribble, dilate_radius=3):
    """scribble: (B,H,W) or (B,1,H,W) tensor, -1/0/1 encoded as above.
    Returns (M_scribble, scribble_label, M_pseudo), each (B,1,H,W) float in {0,1}.
    On the rare pixel where dilated-fg and dilated-bg overlap (strokes close together),
    foreground wins by construction (M_scribble is the union regardless; scribble_label
    only checks fg) -- a fixed, documented convention, not a guess, matching the negligible-
    frequency edge case already noted in spa_masks.py's CPU version."""
    if scribble.dim() == 3:
        scribble = scribble.unsqueeze(1)
    stroke = (scribble != -1).float()
    fg = (scribble == 1).float()

    M_scribble = (gpu_dilate(stroke, dilate_radius) > 0).float()
    scribble_label = (gpu_dilate(fg, dilate_radius) > 0).float()
    M_pseudo = 1.0 - M_scribble
    return M_scribble, scribble_label, M_pseudo


def masked_bce_iou(pred, target, weight):
    """BCE(pred, target) + IoU(pred, target), both restricted/weighted by `weight`
    (broadcastable to pred's (B,1,H,W) shape; a hard 0/1 tier mask, or that mask further
    scaled by a continuous per-pixel confidence in [0,1]). Implements the paper's Lg =
    BCE + IoU structure but tier-restricted rather than averaged over the whole image --
    this is the Two-Tier Confidence Loss's core primitive, used for both L_anchor
    (weight=M_scribble) and L_pseudo (weight=M_pseudo*conf).

    Deliberately does NOT include structure_loss's extra edge-emphasis term
    (weit = 1 + 5*|avgpool(mask)-mask|) -- the tier/confidence weighting IS this
    experiment's replacement for that mechanism, not an addition on top of it."""
    bce_map = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    denom = weight.sum(dim=(1, 2, 3)).clamp_min(1e-6)
    bce = (bce_map * weight).sum(dim=(1, 2, 3)) / denom

    pred_prob = torch.sigmoid(pred)
    inter = (pred_prob * target * weight).sum(dim=(1, 2, 3))
    union = ((pred_prob + target) * weight).sum(dim=(1, 2, 3))
    iou = 1 - (inter + 1) / (union - inter + 1)

    return (bce + iou).mean()


def gpu_erode(mask, radius):
    """Erosion = complement of dilation of the complement (standard morphology identity) --
    reuses gpu_dilate, no separate kernel needed."""
    return 1.0 - gpu_dilate(1.0 - mask, radius)


def compute_boundary_band(mask, radius=8):
    """mask: (B,1,H,W) float tensor (the SAM pseudo-label, `gts`) -- NOT necessarily strictly
    binary as loaded (torchvision's default Resize uses bilinear interpolation, so pixels
    near the original mask edge land at intermediate values, not just {0,1}). Binarized at
    0.5 first so the returned band is a literal boolean mask (band = |signed distance to
    boundary| < radius), matching the spec exactly rather than silently returning a
    continuous "soft" edge weight.
    dilate(mask,r) is everything within r px of the fg region (fg plus an r-px halo outside
    it); erode(mask,r) is fg shrunk by r px (interior fg, at distance >= r from the boundary).
    Their difference is exactly the near-edge band, computed with two fast GPU dilations
    instead of a CPU distance transform."""
    mask_bin = (mask > 0.5).float()
    dilated = gpu_dilate(mask_bin, radius)
    eroded = gpu_erode(mask_bin, radius)
    return (dilated - eroded).clamp(0, 1)


_sobel_kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_sobel_kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)


def _sobel_edges(x):
    """x: (B,1,H,W) in [0,1] -> (B,1,H,W) gradient magnitude, same spatial size (padding=1).
    Identical to Exp.4/Exp.11's boundary_loss Sobel implementation."""
    kx = _sobel_kernel_x.to(device=x.device, dtype=x.dtype)
    ky = _sobel_kernel_y.to(device=x.device, dtype=x.dtype)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def masked_boundary_loss(pred_logit, mask, band):
    """Exp.4/Exp.11's Sobel-gradient-matching boundary loss, band-restricted: the mean is
    taken over `band` pixels only (within `radius` px of the pseudo-mask edge) instead of the
    whole image -- the fix for why the un-restricted version diluted its own signal (most of
    an image is flat interior/background, where gradient-matching carries no real boundary
    information; averaging over all of it drowns out the pixels that actually matter)."""
    pred_prob = torch.sigmoid(pred_logit)
    pred_edge = _sobel_edges(pred_prob)
    gt_edge = _sobel_edges(mask)
    diff = torch.abs(pred_edge - gt_edge)
    denom = band.sum(dim=(1, 2, 3)).clamp_min(1e-6)
    return ((diff * band).sum(dim=(1, 2, 3)) / denom).mean()


# --- Phase 4: Mean Teacher (EMA teacher + consistency loss), reusing Exp.12's proven
# mechanism, but with THIS phase's own explicitly-specified schedule (lambda3=0 through
# epoch 40, then linear ramp to 1.0 by epoch 80 -- deliberately different numbers than
# Exp.12's sigmoid-to-epoch-40/weight-2.0 schedule, so a new ramp function, not a reuse). ---

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_color_jitter = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
_random_erasing = T.RandomErasing(p=0.5, scale=(0.02, 0.15), value='random')


def make_strong_aug(images):
    """images: ImageNet-normalized (B,3,H,W) tensor (already weakly-augmented by the
    dataset's own flip/crop/rotation/color-enhance pipeline) -> a strongly-augmented
    normalized tensor. Appearance-only (color jitter + random erasing), no geometric change,
    so gts/scribble/conf alignment is preserved. Identical to Exp.12's version."""
    mean = _IMAGENET_MEAN.to(images.device, images.dtype)
    std = _IMAGENET_STD.to(images.device, images.dtype)
    unnorm = (images * std + mean).clamp(0, 1)
    strong = _random_erasing(_color_jitter(unnorm))
    return (strong - mean) / std


def update_teacher(student, teacher, decay):
    """EMA update: teacher = decay*teacher + (1-decay)*student, applied after each optimizer
    step. Identical mechanism to Exp.12 -- the teacher is a temporally-smoothed copy of the
    student, not the same overfitting network, so it doesn't have Exp.3's hard-pseudo-label-
    regeneration feedback-collapse failure mode."""
    with torch.no_grad():
        for t_param, s_param in zip(teacher.parameters(), student.parameters()):
            t_param.data.mul_(decay).add_(s_param.data, alpha=1 - decay)
        for t_buf, s_buf in zip(teacher.buffers(), student.buffers()):
            t_buf.data.copy_(s_buf.data)


def phase4_consistency_weight(epoch, start_epoch=40, ramp_end_epoch=80, max_weight=1.0):
    """SPA-Net Phase 4's specified schedule: 0 for epoch <= start_epoch (teacher needs to
    stabilize before its signal is useful), then LINEAR ramp to max_weight by ramp_end_epoch,
    constant at max_weight after that. Different shape (linear, not sigmoid) and different
    endpoints (40/80, not 0/40) than Exp.12's mean-teacher ramp -- this phase's own spec,
    not a copy-paste of Exp.12's."""
    if epoch <= start_epoch:
        return 0.0
    if epoch >= ramp_end_epoch:
        return max_weight
    return max_weight * (epoch - start_epoch) / (ramp_end_epoch - start_epoch)
