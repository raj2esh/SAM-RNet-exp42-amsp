#!/bin/bash
# Phase 0.6 — fine-tuning test of reliability-tempered decoder gates. Reproduces results/phase06/.
# Usage: bash analysis/phase06/run_phase06.sh [checks|smoke|train|eval|report|full]   (default: full)
# Single GPU on this server (47 GB); one training process peaks at ~21 GB, so three in parallel OOM.
# The arms therefore train sequentially on GPU 0 (same code, same seed).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ~/miniconda3/bin/activate exp42
A=analysis/phase06
R=results/phase06
S=snapshots/phase06
MODE="${1:-full}"
mkdir -p "$R" "$S"
export CUDA_VISIBLE_DEVICES=0
ARMS="FT0 FT-A FT-E"

checks() { (cd $A && python3 -u checks.py) 2>&1 | tee $R/checks.txt; }

smoke() {
  mkdir -p $R/smoke
  for a in $ARMS; do
    (cd $A && python3 -u train_ft.py --arm $a --epochs 1 --limit 200 --save_path ../../$S/smoke/$a \
       --log_csv ../../$R/smoke/train_log_$a.csv) > $R/smoke/train_stdout_$a.log 2>&1
  done
  (cd $A && python3 -u eval_ft.py --arm Exp42 --tag Exp42 --dataset CAMO --out ../../$R/smoke --limit 100)
  for a in $ARMS; do
    (cd $A && python3 -u eval_ft.py --arm $a --ckpt $S/smoke/$a/Net_epoch_1.pth --tag $a --dataset CAMO --out ../../$R/smoke --limit 100)
    (cd $A && python3 -u eval_ft.py --arm $a --ckpt $S/smoke/$a/Net_epoch_1_ema.pth --tag ${a}_ema --dataset CAMO --out ../../$R/smoke --limit 100)
  done
  cp $R/checks.txt $R/smoke/ 2>/dev/null || true
  (cd $A && python3 report_ft.py --out ../../$R/smoke --datasets CAMO --ckpt_root $S/smoke --epochs 1)
}

train() {
  for a in $ARMS; do
    (cd $A && python3 -u train_ft.py --arm $a --save_path ../../$S/$a --log_csv ../../$R/train_log_$a.csv) \
      > $R/train_stdout_$a.log 2>&1
  done
}

evaluate() {
  for d in CAMO COD10K NC4K; do
    (cd $A && python3 -u eval_ft.py --arm Exp42 --tag Exp42 --dataset $d --out ../../$R --workers 4) &
    for a in $ARMS; do
      (cd $A && python3 -u eval_ft.py --arm $a --ckpt $S/$a/Net_epoch_40.pth --tag $a --dataset $d --out ../../$R --workers 4) &
      (cd $A && python3 -u eval_ft.py --arm $a --ckpt $S/$a/Net_epoch_40_ema.pth --tag ${a}_ema --dataset $d --out ../../$R --workers 4) &
    done
    wait
  done
}

report() { (cd $A && python3 report_ft.py --out ../../$R); cat $R/TABLES.md; }

case "$MODE" in
  checks) checks ;;
  smoke)  smoke ;;
  train)  train ;;
  eval)   evaluate ;;
  report) report ;;
  full)   checks; smoke; train; evaluate; report ;;
  *) echo "usage: $0 [checks|smoke|train|eval|report|full]"; exit 1 ;;
esac
