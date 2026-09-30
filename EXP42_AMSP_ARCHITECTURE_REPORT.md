# Exp.42-AMSP (SAM-RNet variant) — Architecture Report

Source: `rajesh@10.8.1.109:~/RJ/SAM-RNet-exp42-amsp/` (checkpoint `snapshots/SAM_RNet_Exp42/Net_epoch_best.pth`, verified via strict `load_state_dict` on 2026-09-28).
Base paper: Ge et al., *"SAM-RNet: Weakly-supervised Camouflaged Object Detection via SAM-guided Resolution Iteration Learning"*, IEEE Trans. Big Data, 2025.

This is **not** the authors' released code — it is a from-scratch reimplementation (`custom_arch.py`/`custom_arch_pvt.py`) built after the authors' released repo was found, on inspection, to not literally match several of the paper's own equations (see §7). The backbone and multi-scale feature module were kept from the released code (confirmed faithful); the Interactive Refinement Module, resolution-iteration cascade, and decoder were rewritten as literal implementations of the paper's equations. This lineage matters for comparison: metrics below reflect this reimplementation + a modified weak-supervision signal (AMSP), not the original paper's numbers.

---

## 1. Task & supervision setting

**Weakly-supervised Camouflaged Object Detection (WSCOD).** No pixel-wise ground-truth masks are used for training — supervision comes from **scribble annotations** (sparse foreground/background strokes) converted into SAM-generated pseudo-masks with per-pixel confidence. GT masks are used only for evaluation (CAMO/COD10K/NC4K test sets), never for training or feature construction.

### Weak-label pipeline: Adaptive Multi-Round SAM Prompting (AMSP)
This experiment's specific contribution is not the network, but the pseudo-label generation:
- **Round 1:** scribble-point sampling → SAM predictor call → score-weighted soft mask fusion (same as the project's earlier single-round pipeline).
- **Quality analysis:** connected-component / tiny-island / hole detection, thin-structure estimate (erosion area loss), boundary-uncertainty estimate from SAM's own per-pixel logit magnitude near the boundary.
- **Prompt refinement:** adds new positive points at hole centers and uncovered scribble-fg points; new negative points at tiny isolated blobs, mis-included scribble-bg points, and high-irregularity boundary regions ("boundary leakage").
- **Round 2:** SAM re-run with original + refined points (+ optional bbox from round 1).
- **Fusion:** weighted/majority/confidence-driven (default 0.4/0.6).
- **Confidence score:** unweighted mean of 5 normalized components — predicted IoU, stability score, mask compactness, hole ratio, boundary smoothness.

Output: per-image `Mask` (pseudo-label) + `Confidence` map, feeding the same downstream loss as the project's canonical pipeline.

---

## 2. Network architecture

**Total parameters: 58.47M**, input resolution 448×448.

| Module | Params | Role |
|---|---|---|
| Backbone (PVTv2-b3) | 44.73M | Multi-scale feature extraction |
| ETM ×4 (VFEPM) | 6.77M | Per-scale feature enhancement |
| GPM | 2.36M | Global context / auxiliary prediction |
| IRM + iteration cascade | 2.83M | Coarse-to-fine feature refinement (1 shared module, reused 4×) |
| Decoder (4× DecoderStage) | 1.78M | Coarse-to-fine mask prediction |

### 2.1 Backbone — PVTv2-b3
Pyramid Vision Transformer v2, `embed_dims=(64,128,320,512)`, `depths=(3,4,18,3)`, `num_heads=(1,2,5,8)`, `mlp_ratios=(8,8,4,4)`, `sr_ratios=(8,4,2,1)`, pretrained on ImageNet (official PVT repo release). Produces 4 feature scales at 96/48/24/12 px (for 448 input). This is a scale-up from an earlier PVTv2-b2 variant in the same project lineage — noted as "the single biggest lever" found in this line of experiments, ahead of any decoder-side addition.

### 2.2 ETM (VFEPM) — per-scale feature enhancement, one instance per scale
RFB-inspired multi-branch module:
1. **ECA** (Efficient Channel Attention) gate applied to the input first.
2. Four parallel branches at the gated input: 1×1 conv; two asymmetric-kernel dilated-conv branches (kernels 3, dilation 3 / kernel 5, dilation 5 / kernel 7, dilation 7 — each split into (1×k)+(k×1) convs); concatenated and fused via a 3×3 conv (`conv_cat`), with a 1×1 residual path (`conv_res`) added back.

### 2.3 GPM — global context module
`dim_in=512, dim_out=128`, applied once to the coarsest backbone feature (f4). Produces an auxiliary global prediction, used twice in the loss (documented as a pragmatic mapping — the paper's eq.6 only specifies 4 prediction terms, but the released loss code consumes 6 prediction slots + 4 iteration outputs).

### 2.4 IRM — Interactive Refinement Module (eq. 3–4), one shared module reused 4×
- **DualContextGate (eq.3):** sum of two attention-style gates — a global-context channel gate (softmax-pooled spatial context → channel gate) and a local-global spatial gate (channel-softmax pooled query → spatial gate).
- **SigmoidSelfAttention (eq.4):** self-attention with a **sigmoid** (not softmax) affinity function; zero-initialized output projection (identity at init).
- Deliberate structural correction vs. the released code: the released repo actually implements Slot Attention + Pyramid Split Attention here (not this paper's own eq.3-4 formula), and a generic RCAB decoder (not eq.5's DEF). This reimplementation replaces both with literal equation implementations while keeping the confirmed-faithful backbone+ETM.

### 2.5 Resolution-Iteration cascade (§III-C)
Coarse-to-fine, one shared IRM applied 4×, feedback via `Sq(Concat(upsampled coarser output, current scale feature))`:
```
In=1 (scale 12): IRM(f4'')              -> h4
In=2 (scale 24): IRM(Sq(f3'', up(h4)))  -> h3
In=3 (scale 48): IRM(Sq(f2'', up(h3)))  -> h2
In=4 (scale 96): IRM(Sq(f1'', up(h2)))  -> h1
```
`Sq` = 5×5 conv + BN + ReLU, channel-compresses the concatenated (2C) tensor back to C. Each step also produces a 1-channel iteration-supervision logit (zero-init head) used for eq.6's iterative feedback loss `Li`.

### 2.6 Decoder — DEF-based (eq. 5), 4 cascaded stages (P4→P3→P2→P1)
`DEF(x) = x + CRC(x) * sigmoid(CRC(GlobalPool(CRC(x))))`, CRC = Conv1×1→ReLU→Conv1×1; zero-init so DEF starts as identity. Each `DecoderStage` splits the input feature into a "gated-out" and "gated-in" branch using the *previous* (coarser) stage's prediction as a spatial gate (`sigmoid(prev_pred)`), runs each through its own DEF, concatenates, fuses with 3×3+1×1 conv, and predicts a 1-channel logit (zero-init).

### 2.7 Output signature (7 tensors, all upsampled to input resolution)
| Index | Content |
|---|---|
| 0 | GPM prediction (aux, minor loss weight) |
| 1–3 | Decoder P4, P3, P2 (coarse→mid) |
| 4 | **Decoder P1 — the final prediction** (what evaluation/inference uses) |
| 5 | GPM prediction (aux, full loss weight — documented as a pragmatic dual-use of the one pre-existing, unflagged module) |
| 6 | List of 4 iteration-cascade logits (iterative feedback supervision) |

---

## 3. Loss function — SPA-Net Two-Tier Confidence Loss + boundary + mean-teacher consistency

- **Two-Tier Confidence Loss** (`masked_bce_iou`): tier-restricted `BCE + IoU`, computed separately for (a) `L_anchor`: pixels within the dilated scribble region (`M_scribble`, dilation radius 3), full confidence weight; (b) `L_pseudo`: everything outside the scribble region (`M_pseudo`), weighted additionally by the AMSP per-pixel confidence map. Deliberately omits the classic `structure_loss` edge-emphasis term (`1+5|avgpool(mask)-mask|`) — the tier/confidence weighting is this design's stand-in for that mechanism.
- **Boundary loss** (`masked_boundary_loss`): Sobel-gradient matching between prediction and pseudo-mask, restricted to an 8px band around the pseudo-mask boundary (`compute_boundary_band`, dilate-minus-erode), not averaged over the whole image (found to dilute signal when unrestricted).
- **Mean-Teacher consistency** (Phase 4): EMA teacher (`decay=0.999`) of the student network; consistency loss between student prediction on strongly-augmented input (color jitter + random erasing, appearance-only) and teacher prediction on weakly-augmented input. Weight ramps **linearly** from 0 at epoch 40 to 1.0 at epoch 80, then constant.
- Loss weights: `lambda1=1.0` (anchor/pseudo BCE+IoU), `lambda2=5.0` (boundary), `anchor_dilate_radius=3`, `boundary_band_radius=8`.

---

## 4. Training configuration
| Setting | Value |
|---|---|
| Epochs | 200 |
| Batch size | 8 |
| Train resolution | 448×448 |
| Train data | `data_combined/TrainDataset/` (AMSP pseudo-labels: Mask + Confidence) |
| Val root (during training) | `datasets/CAMO/Test/` |
| EMA decay | 0.999 |
| Consistency schedule | 0 until epoch 40, linear ramp to 1.0 by epoch 80 |

`Train.py` itself is **byte-identical** to the prior experiment's (Exp.26) — the only change in this experiment is which pseudo-label data is fed in (AMSP vs. single-round SAM masks).

---

## 5. Inference-time technique: Detect-then-Zoom + Floor
Not part of the trained network — a test-time procedure (`detect_then_zoom_exp42.py`):
1. Coarse full-image inference at 448×448.
2. Threshold ladder `[0.3, 0.15, 0.05]` (first non-empty) to get an object bounding box from the coarse probability map.
3. Pad box by 45%, enforce a minimum crop of 30% of image dimensions.
4. Re-run inference on the **cropped region alone** (effectively higher relative resolution for small/thin objects), splice the zoomed prediction back into the full-resolution probability map.
5. **Floor**: zero out any final pixel probability `< 0.08` ("floor008" — the "8" in the naming = 8%).

On this evaluation, 100% of images in all three test sets took the zoom path (`coarse_only=0` everywhere), i.e. the coarse pass always found a candidate region.

---

## 6. Benchmark results (this run, 2026-09-28, GPU 0, zoom+floor008)

| Dataset | n (images) | S-measure ↑ | MAE ↓ | E-measure ↑ | weighted F-measure ↑ |
|---|---|---|---|---|---|
| CAMO | 250 | 0.8674 | 0.0487 | 0.9202 | 0.8267 |
| COD10K | 2026 | 0.8669 | 0.0247 | 0.9243 | 0.7999 |
| NC4K | 4121 | 0.8769 | 0.0367 | 0.9229 | 0.8326 |

Metrics: `Smeasure`, `MAE`, mean `Emeasure` (curve), `weighted Fmeasure`, via `evaluation/sod_metrics.py` (standard SOD/COD metric implementations). Checkpoint: `Net_epoch_best.pth`, strict-loaded (0 missing/unexpected keys).

---

## 7. What to check before comparing against other methods' published numbers
- **Supervision level**: this is scribble + SAM-pseudo-label weak supervision, not full mask supervision — only compare against other WSCOD methods, not fully-supervised COD SOTA (SINet, ZoomNet, FSPNet, etc.), or note the gap explicitly if you do.
- **This is a reimplementation, not the original SAM-RNet code** — differences from the original paper's reported numbers may reflect either the AMSP pseudo-label change (this experiment's actual variable) or residual differences between this eq.3-5 reimplementation and whatever the original released code actually converged to. The report in `~/RJ/SAM-RNet-main` (released repo, `ResNet50` variant, different backbone) would be the more apples-to-apples "original released code" baseline if needed.
- **Inference-time augmentation**: the detect-then-zoom+floor procedure materially affects reported numbers and is not part of the base architecture — if comparing to a baseline method's numbers, check whether that baseline uses any equivalent test-time augmentation, or report both "backbone-only" and "+zoom+floor" numbers for a fair comparison.
- **Backbone**: PVTv2-b3, ImageNet-pretrained — note this when comparing to methods using ResNet50/Res2Net or other transformer backbones, since backbone alone was found to be "the single biggest lever" in this project's own experiment history.
