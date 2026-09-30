# Exp.42-AMSP — Weak-Supervision Verification Audit

**Question:** Is `~/RJ/SAM-RNet-exp42-amsp` genuinely weakly-supervised COD, or does full ground-truth leak into training anywhere?

**Verdict: CONFIRMED — genuinely weakly-supervised.** Real GT masks are used only for validation-time model selection and post-hoc evaluation, never for computing the training loss or generating the pseudo-labels. Every code path was traced, not assumed.

Method: read every file in the chain from raw data → pseudo-label generation → dataset loader → training loop → loss functions, plus one empirical pixel-level check. All claims below are FACTs verified directly against source on `rajesh@10.8.1.109`, not inferred from filenames or comments alone.

---

## 1. Pseudo-label generation has zero access to GT

**File:** `~/RJ/SAM-RNet-exp13-spanet/generate_amsp_pseudolabels.py` (produces the `Combination`/AMSP pseudo-masks this experiment trains on)

- Hardcoded inputs (lines 54–56): `IMG_DIR` (raw images), `SCR_DIR` (scribble annotations), `CKPT` (SAM checkpoint). No GT path defined anywhere in the file.
- `grep -i 'gt_dir\|gt_root\|ground.truth\|/GT/'` across the entire file: **zero matches**.
- CLI arguments (`--adaptive_prompting`, `--second_round`, `--max_positive/negative_points`, `--use_box_prompt`, `--fusion_method`, `--cache_pseudo_labels`, `--limit`): none reference GT.
- Pipeline (from the module docstring): scribble-point sampling → SAM call → quality analysis (connected components, holes, thin structures, SAM's own boundary-logit uncertainty) → prompt refinement → second SAM round → confidence-weighted fusion. Every signal used to build/refine/score the pseudo-mask is either the raw image, the scribble, or SAM's own outputs — never GT.

## 2. The training data loader is pointed at pseudo-labels, not GT — verified at the call site, not just by folder naming

**File:** `~/RJ/SAM-RNet-exp42-amsp/Train.py`, lines 465–469 (the one active, uncommented loader call):
```python
train_loader = get_loader_scribble_conf(image_root=opt.train_root + 'Imgs/',
                          gt_root=opt.train_root + 'Combination/',   # <- AMSP pseudo-mask dir, NOT 'GT/'
                          scribble_root=opt.train_root + 'Scribble/',
                          conf_root=opt.train_root + 'Confidence/', ...)
```
This matters because `data_combined/TrainDataset/` on disk actually contains **both** a `GT/` folder and a `Combination/` folder side by side (confirmed via `ls`) — it would be easy for a careless loader call to point at the wrong one. It doesn't: the `gt_root` parameter (a confusing name, inherited from the original codebase) is explicitly set to `'Combination/'`.

**Confirmed at the class level too** — `PolypObjDataset_scribble_conf` (`utils/data_val.py:471`) is fully generic: it builds `self.gts` purely from whatever `gt_root` string is passed to its constructor, with no hardcoded fallback or secondary path to a real-GT directory anywhere in the class body.

## 3. The training loss only ever touches scribble + pseudo-label + confidence

**File:** `Train.py`, training loop (lines 211–279):
```python
for i, (images, gts, scribble, gt_smalls, conf) in enumerate(train_loader, start=1):
    ...
    M_scribble, scribble_label, M_pseudo = build_tier_masks_gpu(scribble, ...)
    # Tier 1 (anchor): masked_bce_iou(pred, scribble_label, M_scribble)
    # Tier 2 (pseudo):  masked_bce_iou(pred, gts, pseudo_weight)   # gts = Combination pseudo-mask, weighted by conf
    loss_boundary_* = masked_boundary_loss(preds[...], gts, boundary_band)   # also uses gts = pseudo-mask
    ...
    loss.backward()
    optimizer.step()
```
`gts` in this scope is the tensor loaded from `Combination/` (§2) — the AMSP pseudo-mask — not real GT. There is exactly **one** `loss.backward()` call in the entire file, and every tensor feeding into the loss chain above it traces back to scribble/pseudo-label/confidence data. Mean-teacher consistency loss (Phase 4) compares the student's prediction on a strongly-augmented image against the EMA teacher's prediction on the same (weakly-augmented) image — also GT-free, purely a self-consistency signal.

## 4. Real GT is used only for validation-time model selection — never backpropagated

**File:** `Train.py`, `val()` function (lines 339–372):
```python
def val(test_loader, model, epoch, save_path, writer):
    model.eval()
    with torch.no_grad():           # <- no gradients computed here at all
        for i in range(test_loader.size):
            image, gt, name, img_for_post = test_loader.load_data()   # gt = real GT, from val_root
            ...
            mae_sum += np.sum(np.abs(res - gt)) ...
        if mae < best_mae:
            torch.save(model.state_dict(), save_path + 'Net_epoch_best.pth')   # checkpoint selection only
```
`val_loader` is built separately (`Train.py:474-477`) from `opt.val_root + 'GT/'` (a *test*-set split, `datasets/CAMO/Test/`), wrapped in `torch.no_grad()`, and used only to (a) log a monitoring MAE curve and (b) decide which epoch's weights to keep as `Net_epoch_best.pth`. Model-selection-by-labeled-validation-set is standard practice in the weakly-supervised literature (the model never trains ON these labels) — it does not make training "supervised."

**Exhaustive check for any other GT read path:** searched every `.py` file in the project for `train_root.*GT`, `TrainDataset.*GT`, `'GT/'`. Every hit is either (a) `opt.val_root + 'GT/'` in `Train.py`/`Train_H14.py`/`Train_swa_continue.py` (validation only, same pattern as above), or (b) standalone offline diagnostic scripts (`label_quality_by_area.py`, `trainset_area_histogram.py`, `eval_exp18_trainset.py`, `zoom_sweep_blend_floor.py`) that read GT purely to *measure pseudo-label quality* against it for analysis/reporting — none of these feed back into any training run. `zoom_sweep_blend_floor.py` line 134 even self-documents this: `# real GT, never used as loss signal`.

## 5. Empirical check: scribbles are actually sparse, not disguised full masks

Directly compared GT masks against their paired scribble files (`~/RJ/SAM-RNet-fresh/data_combined/TrainDataset/`, live/uncorrupted copy) for 3 CAMO training images:

| Image | GT foreground fraction (dense mask) | Scribble: unlabeled / class-A / class-B pixel fractions |
|---|---|---|
| CAMO_camourflage_00001 | 17.8% | 95.8% / 1.5% / 2.7% |
| CAMO_camourflage_00002 | 2.9% | 95.0% / 2.8% / 2.2% |
| CAMO_camourflage_00003 | 19.2% | 97.7% / 0.8% / 1.5% |

GT is a dense, contiguous region covering the actual object extent. Scribbles are **95–98% unlabeled** — only 2–5% of pixels carry any annotation (thin strokes), matching the `-1`/unlabeled convention documented in `spa_losses.py`'s dataset-tensor comment. This is a categorically different, much weaker signal than the dense masks — confirms the "scribble" label isn't a misnomer for something denser.

---

## Summary

| Check | Result |
|---|---|
| Pseudo-label generator reads GT? | **No** — image + scribble + SAM only |
| Training loader's `gt_root` points at real GT? | **No** — points at `Combination/` (AMSP pseudo-mask) |
| Training loss (`loss.backward()`) touches real GT? | **No** — only scribble-tier + pseudo-tier + boundary-on-pseudo + consistency |
| Real GT used anywhere? | Yes — `val()` only, under `torch.no_grad()`, for MAE monitoring + best-checkpoint selection (standard, not a supervision leak) |
| Scribbles empirically sparse vs. dense GT? | **Yes** — 95–98% unlabeled pixels vs. GT's dense coverage |

This is a legitimate weakly-supervised COD setup by the standard definition used in the WSCOD literature (sparse annotation + pseudo-label self-training, GT reserved for evaluation/model-selection only).
