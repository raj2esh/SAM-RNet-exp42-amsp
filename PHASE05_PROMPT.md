# Phase 0.5 — Frozen Reliability Probe

**Objective**: Train lightweight reliability heads on weak targets (scribbles + AMSP Confidence) to approximate oracle gating. Frozen Exp.42 backbone. Evaluate on test set and measure gating effectiveness.

## Architecture

Three reliability heads (one per decoder stage):
- **P4 head**: gates P3
- **P3 head**: gates P2  
- **P2 head**: gates P1

**Input per stage**: `concat[detached_stage_features (C_d channels), sigmoid(P_k) (1), entropy(P_k) (1)]`

**Layers**:
- Depthwise separable 3×3 on (C_d + 2) channels
- 1×1 to 16 channels
- ReLU
- 1×1 to 1 channel
- Sigmoid
- Final bias init: 2.2

## Training

**Dataset**: Reuse `Train.py` loader
- Raw (undilated) scribble map
- AMSP Mask and Confidence
- Strong augmentation from Train.py
- 448×448 input

**Frozen model**: Exp.42 backbone (Net_epoch_best.pth)
- All parameters frozen
- BatchNorm in eval mode
- Gradients only through 3 heads

**Weak targets** at 448×448:
- On scribble pixels: `y_ref = raw_scribble_label`, weight κ = 1
- Else: `y_ref = AMSP_Mask`, weight κ = `Confidence × (1 − entropy(Mask))`
- Target: `t = 1 − |upsampled_sigmoid(P_k) − y_ref|` (detached)

**Training loop**:
- 20 epochs
- Optimizer: AdamW lr=1e-3, weight_decay=1e-4, seed=0
- Loss: `κ-weighted BCE(upsampled_r_k, t) / sum(κ)`
- Log per epoch: κ-weighted share of pixels with `t < 0.5`

## Test Evaluation

**Per dataset** (CAMO, COD10K, NC4K):

**Step 5**: AUROC and AP for detecting wrong pixels at each stage's resolution
- **Metric (a)**: Reliability score `1 − r_k`
- **Metric (b)**: Entropy `u(P_k) = −p·log(p) − (1−p)·log(1−p) / log(2)`
- **Metric (c)**: Negative distance to 0.5 contour of P_k
- Repeat all three on confident pixels only: `|p − 0.5| > 0.4`
- Use sklearn.metrics: `roc_auc_score`, `average_precision_score` pooled over all pixels

**Output format**:
```
Dataset  Stage  Metric        AUROC    AP
CAMO     P4     Reliability   0.xxxx   0.xxxx
         P4     Entropy       0.xxxx   0.xxxx
         ...
Confident pixels (|p-0.5| > 0.4):
CAMO     P4     Reliability   0.xxxx   0.xxxx
         ...
```

**Step 6**: Test-time gating with T5 harness
- Variants: `G_probe` (r_k < 0.5 gates), `G_probe_random` (size-matched), `soften_probe` (base P1 set to 0.5 at masked union)
- Per image: Sm, wFm, MAE, max F, mean F, mask shares, flip stats
- Paired bootstrap contrasts (10k, seed=0):
  - `G_probe − base`
  - `G_probe − G_probe_random`
  - `G_probe − G_entropy`
  - `soften_probe − base`

**Output format**:
```
Dataset  Variant          Sm        wFm       MAE       Mask%   Wrong→Right  Right→Wrong  Max F   Mean F
CAMO     base             0.xxxx    0.xxxx    0.xxxx    —       —            —            0.xxxx  0.xxxx
         G_probe          0.xxxx    0.xxxx    0.xxxx    0.xxxx  0.xxxx       0.xxxx       0.xxxx  0.xxxx
         soften_probe     0.xxxx    0.xxxx    0.xxxx    0.xxxx  —            —            0.xxxx  0.xxxx

Contrasts (bootstrap, seed 0):
Contrast                 Metric    Δ Mean     95% CI              Excl 0?
G_probe − base           Sm        +0.xxxx    [+0.xxxx, +0.xxxx]  yes/no
...
```

## Implementation Notes

1. **Scribble loading**: Find raw scribble file path in Train.py; load directly if class exposes dilated only
2. **Entropy normalization**: `u_norm = entropy / log(2)` to normalize to [0, 1]
3. **F-measure**: Plain F (precision-recall over 256 thresholds, β² = 0.3) from metrics.py
4. **T5 harness**: Reuse T5 Forward hooks to apply gates at decoder stages
5. **Bootstrap**: Paired contrasts with `np.random.choice` resampling, 10k resamples, seed 0

## Output

Print all results verbatim (no summaries):
- Training log: 20 epochs, κ-weighted loss per epoch, share pixels with t < 0.5
- Step 5: AUROC/AP tables (Table A)
- Step 6: Metrics + flip stats (Table B), Contrasts (Table C)

## Files

- **Input**: Train.py (dataset), Net_epoch_best.pth (model), results/phase0/*_knockout_results.csv (T5 results)
- **Output**: results/phase0/p05_probe_training.log, results/phase0/p05_probe_eval.txt
