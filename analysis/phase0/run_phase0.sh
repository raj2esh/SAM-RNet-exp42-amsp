#!/bin/bash
# Phase 0 — Complete analysis pipeline
# Usage: cd ~/RJ/SAM-RNet-exp42-amsp && bash analysis/phase0/run_phase0.sh

set -e

PHASE0_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname $(dirname $PHASE0_DIR))"
RESULTS_DIR="results/phase0"

echo "=================================="
echo "Phase 0 Analysis Pipeline"
echo "=================================="
echo "Repo root: $REPO_ROOT"
echo "Phase 0 dir: $PHASE0_DIR"
echo ""

cd "$REPO_ROOT"

# Create results directories
mkdir -p "$RESULTS_DIR"/{CAMO,COD10K,NC4K}

# T0: Architecture Reconstruction
echo "[T0] Architecture Reconstruction..."
python3 "$PHASE0_DIR/t0_arch_recon.py" > "$RESULTS_DIR/ARCH_NOTES_raw.txt" 2>&1

# Extract key info for ARCH_NOTES.md
# (Already written as a static file by the setup; this confirms model loads correctly)
echo "[T0] ✓ Architecture verified"
echo ""

# T1: Sanity Check and Inference Variants
echo "[T1] Sanity check and inference variants..."
python3 "$PHASE0_DIR/t1_sanity_check.py" | tee "$RESULTS_DIR/t1_output.log"

# Check if T1 passed
if [ $? -ne 0 ]; then
    echo ""
    echo "❌ T1 failed. Stopping here."
    exit 1
fi

echo ""
echo "[T1] ✓ Sanity check passed"
echo ""

# T2-T7 would go here (to be implemented)
echo "=================================="
echo "T0 and T1 complete. Ready for T2-T7."
echo "Results in: $RESULTS_DIR/"
echo "=================================="
