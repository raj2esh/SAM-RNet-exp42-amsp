#!/bin/bash

# Post-T5 Pipeline (Final Version)
# After T5 completes all datasets:
# 1. Fix KG variants, rerun G_oracle with flip stats + compute G_soften_oracle
# 2. Run G_entropy
# 3. Run final T7 with contrasts

set -e

cd ~/RJ/SAM-RNet-exp42-amsp

source ~/miniconda3/bin/activate exp42

echo "========================================================================"
echo "POST-T5 PIPELINE (FINAL)"
echo "========================================================================"
echo ""

echo "[1/2] Final pass: fix KG, rerun G_oracle + G_soften, run G_entropy..."
python3 analysis/phase0/t5_final_pass.py

echo ""
echo "[2/2] Computing bootstrap with contrasts..."
python3 analysis/phase0/t7_final.py

echo ""
echo "========================================================================"
echo "POST-T5 PIPELINE COMPLETE"
echo "========================================================================"
echo ""
echo "Key outputs:"
echo "  - results/phase0/{dataset}/t5_knockout_results.csv"
echo "    Columns: fname, base_*, K_oracle_*, K_random_*, G_oracle_*, G_random_*,"
echo "             G_soften_oracle_*, G_entropy_*, KG_oracle_*, KG_random_*"
echo "             G_oracle_wrong_to_right, G_oracle_right_to_wrong"
echo ""
echo "  - Console T7 output:"
echo "    Part 1: All variants Δ vs base"
echo "    Part 2: Paired contrasts (G_oracle-G_random, etc.)"
echo "    Part 3: G_oracle flip statistics per dataset"
