#!/bin/bash
# Phase 0.6b — checkpoint check + fixed-strength gate arms (FT-Af, FT-Ef). Reproduces results/phase06b/.
# Usage: bash analysis/phase06b/run_phase06b.sh [ckpt|smoke|e0|train|eval|report|all]  (default: all)
# The GPU is shared: training starts only when >= MIN_FREE_MB of GPU memory is free (one arm peaks ~21 GB).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ~/miniconda3/bin/activate exp42
A=analysis/phase06b
R=results/phase06b
S=snapshots/phase06b
MODE="${1:-all}"
MIN_FREE_MB=${MIN_FREE_MB:-30000}
mkdir -p "$R" "$S"
export CUDA_VISIBLE_DEVICES=0
ARMS="FT-Af FT-Ef"

wait_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$MIN_FREE_MB" ] && { echo "[gpu] $(date -u) free=${free}MiB >= ${MIN_FREE_MB}; starting $1"; return; }
    echo "[gpu] $(date -u) free=${free}MiB < ${MIN_FREE_MB}; waiting before $1"; sleep 300
  done
}

ckpt() {
  python3 $A/lr_replay.py > $R/lr_replay.txt
  for d in CAMO COD10K NC4K; do
    [ -f $R/per_image_Exp42_e160_$d.csv ] || (cd analysis/phase06 && python3 -u eval_ft.py --arm FT0 \
      --ckpt snapshots/SAM_RNet_Exp42/Net_epoch_160.pth --tag Exp42_e160 --dataset $d --out ../../$R --workers 6)
  done
}

smoke() {
  mkdir -p $R/smoke
  for a in $ARMS; do
    wait_gpu "smoke $a"
    (cd $A && python3 -u train_fixed.py --arm $a --epochs 1 --limit 200 --save_path ../../$S/smoke/$a \
       --log_csv ../../$R/smoke/train_log_$a.csv) > $R/smoke/train_stdout_$a.log 2>&1
    (cd $A && python3 -u eval_fixed.py --arm $a --ckpt $S/smoke/$a/Net_epoch_1.pth --tag $a --dataset CAMO \
       --out ../../$R/smoke --limit 20) > $R/smoke/eval_stdout_$a.log 2>&1
  done
}

e0() {
  for a in $ARMS; do
    for d in CAMO COD10K NC4K; do
      (cd $A && python3 -u eval_fixed.py --arm $a --ckpt INIT --tag ${a}_e0 --dataset $d --out ../../$R --workers 6)
    done
  done
}

train() {
  for a in $ARMS; do
    [ -f $S/$a/Net_epoch_40.pth ] && continue
    wait_gpu "train $a"
    (cd $A && python3 -u train_fixed.py --arm $a --save_path ../../$S/$a --log_csv ../../$R/train_log_$a.csv) \
      > $R/train_stdout_$a.log 2>&1
  done
}

evaluate() {
  for d in CAMO COD10K NC4K; do
    for a in $ARMS; do
      (cd $A && python3 -u eval_fixed.py --arm $a --ckpt $S/$a/Net_epoch_40.pth --tag $a --dataset $d --out ../../$R --workers 4) &
      (cd $A && python3 -u eval_fixed.py --arm $a --ckpt $S/$a/Net_epoch_40_ema.pth --tag ${a}_ema --dataset $d --out ../../$R --workers 4) &
    done
    wait
  done
}

report() { (cd $A && python3 report_b.py); cat $R/TABLES.md; }

case "$MODE" in
  ckpt) ckpt ;;
  smoke) smoke ;;
  e0) e0 ;;
  train) train ;;
  eval) evaluate ;;
  report) report ;;
  all) ckpt; e0; smoke; train; evaluate; report ;;
  *) echo "usage: $0 [ckpt|smoke|e0|train|eval|report|all]"; exit 1 ;;
esac
