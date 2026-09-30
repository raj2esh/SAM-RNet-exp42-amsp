#!/bin/bash

# Post-T5 Pipeline
# Runs after initial T5 completes:
# 1. Fix and rerun KG variants
# 2. Run extended variants with controls
# 3. Run final T7 with all 8 variants

cd ~/RJ/SAM-RNet-exp42-amsp

source ~/miniconda3/bin/activate exp42

echo "========================================================================"
echo "POST-T5 PIPELINE"
echo "========================================================================"
echo ""

echo "[1/3] Rerunning KG variants with fix..."
python3 analysis/phase0/t5_kg_rerun.py

echo ""
echo "[2/3] Running extended variants with controls..."
python3 analysis/phase0/t5_extended.py

echo ""
echo "[3/3] Computing bootstrap statistics..."
python3 analysis/phase0/t7_extended.py

echo ""
echo "========================================================================"
echo "POST-T5 PIPELINE COMPLETE"
echo "========================================================================"
echo ""
echo "Output files:"
echo "  - results/phase0/{dataset}/t5_knockout_results.csv (updated KG variants)"
echo "  - results/phase0/{dataset}/t5_extended_results.csv (all 8 variants)"
echo ""
echo "Variants tested:"
echo "  - K_oracle, K_random (cascade interventions)"
echo "  - G_oracle, G_random (decoder interventions)"
echo "  - G_soften_oracle (control: post-processed base)"
echo "  - G_entropy (control: GT-free entropy gating)"
echo "  - KG_oracle, KG_random (combined cascade + decoder)"
