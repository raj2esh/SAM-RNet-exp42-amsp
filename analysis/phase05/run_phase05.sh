#!/bin/bash
# Phase 0.5 — frozen reliability probe on Exp.42-AMSP. Reproduces everything in results/phase05/.
# Usage: bash analysis/phase05/run_phase05.sh [smoke|full|all]   (default: all = smoke then full)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ~/miniconda3/bin/activate exp42
A=analysis/phase05
R=results/phase05
MODE="${1:-all}"
mkdir -p "$R"

step0() {
  python3 analysis/phase0/t7_final.py > "$R/step0_t7_final.txt" 2>&1
  (cd $A && python3 p05_step0_extra.py) > "$R/step0_kg_oracle_minus_g_oracle.txt" 2>&1
}

smoke() {
  S=$R/smoke
  mkdir -p $S
  (cd $A && python3 -u p05_probe.py --out ../../$S --epochs 1 --limit 200) 2>&1 | tee $S/train_stdout.log
  (cd $A && python3 -u p05_eval.py --dataset CAMO --heads ../../$S/heads.pth --out ../../$S --limit 100) 2>&1 | tee $S/eval_stdout.log
  (cd $A && python3 p05_report.py --out ../../$S --datasets CAMO)
}

full() {
  step0
  (cd $A && python3 -u p05_probe.py --out ../../$R) 2>&1 | tee $R/train_stdout.log
  for d in CAMO COD10K NC4K; do
    (cd $A && python3 -u p05_eval.py --dataset $d --heads ../../$R/heads.pth --out ../../$R) 2>&1 | tee $R/eval_${d}_stdout.log &
  done
  wait
  (cd $A && python3 p05_report.py --out ../../$R)
  cat $R/TABLES.md
}

case "$MODE" in
  smoke) smoke ;;
  full)  full ;;
  all)   smoke; full ;;
  *) echo "usage: $0 [smoke|full|all]"; exit 1 ;;
esac
