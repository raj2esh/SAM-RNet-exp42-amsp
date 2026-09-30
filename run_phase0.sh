#!/bin/bash

# Phase 0 — Full Oracle Ceiling Analysis Pipeline
# Usage: bash run_phase0.sh [task]
#   task: t1, t4, t5, t5-report, t7, all (default: all)

set -e

cd "$(dirname "$(readlink -f "$0")")/.."

echo "========================================================================"
echo "PHASE 0 — Oracle Ceiling Analysis Pipeline"
echo "========================================================================"
echo ""

# Activate conda environment
source ~/miniconda3/bin/activate exp42

# Default: run all tasks
TASK="${1:-all}"

# ========================================================================
# T1 — Sanity Check (verify baseline inference)
# ========================================================================
run_t1() {
    echo "[T1] Running sanity check..."
    python3 analysis/phase0/t1_sanity_check.py
    echo "✓ T1 complete"
}

# ========================================================================
# T4 — Error Propagation Analysis
# ========================================================================
run_t4() {
    echo "[T4] Running error propagation analysis..."
    python3 analysis/phase0/t4_enhanced_analysis.py
    echo "✓ T4 complete"
}

# ========================================================================
# T5 — Oracle Knockouts (All-Steps)
# ========================================================================
run_t5() {
    echo "[T5] Running oracle knockouts..."
    echo "     (This will take 2-3 hours for all datasets)"
    python3 analysis/phase0/t5_execute_now.py
    echo "✓ T5 complete"
}

# ========================================================================
# T5 Report — Variant Analysis
# ========================================================================
run_t5_report() {
    echo "[T5-Report] Generating variant report..."
    python3 analysis/phase0/t5_report_template.py
    echo "✓ T5 report complete"
}

# ========================================================================
# T7 — Bootstrap Statistics
# ========================================================================
run_t7() {
    echo "[T7] Computing bootstrap statistics..."
    python3 analysis/phase0/t7_bootstrap.py
    echo "✓ T7 complete"
}

# ========================================================================
# Gate 1 Decision Checklist
# ========================================================================
print_decision_checklist() {
    echo ""
    echo "========================================================================"
    echo "GATE 1 DECISION CHECKLIST"
    echo "========================================================================"
    echo ""
    echo "Review results/phase0/T5_VARIANTS_REPORT.txt and bootstrap output above:"
    echo ""
    echo "Decision Logic:"
    echo ""
    echo "  [ ] Oracle beats base on 2+ datasets?"
    echo "      (Check Δ Sm or wFm in K/G/KG tables, CI must exclude 0)"
    echo ""
    echo "  [ ] Oracle beats random on 2+ datasets?"
    echo "      (K_oracle > K_random, G_oracle > G_random, CIs exclude 0)"
    echo ""
    echo "  Outcome:"
    echo "    • Both yes → OUTCOME 1: BUILD TRUST-RNet"
    echo "      Targeting helps, oracle > base. Weak labels may work."
    echo ""
    echo "    • Oracle > random only → OUTCOME 2: PROBE"
    echo "      Targeting helps but test-time edit hurts. Need to train gates."
    echo ""
    echo "    • No to both → OUTCOME 3: PIVOT"
    echo "      Mechanism not compatible with this architecture."
    echo ""
    echo "========================================================================"
    echo "Next Steps:"
    echo "  • Outcome 1: Implement TRUST-RNet training loop"
    echo "  • Outcome 2: Run short fine-tuning probe with oracle masks"
    echo "  • Outcome 3: Investigate label quality or architectural changes"
    echo "========================================================================"
}

# ========================================================================
# Main execution
# ========================================================================
case "$TASK" in
    t1)
        run_t1
        ;;
    t4)
        run_t4
        ;;
    t5)
        run_t5
        ;;
    t5-report)
        run_t5_report
        ;;
    t7)
        run_t7
        print_decision_checklist
        ;;
    all)
        echo "Running full pipeline: T1 → T4 → T5 → T5-Report → T7"
        echo ""
        # T1 is quick
        run_t1
        echo ""
        # T4 is quick
        run_t4
        echo ""
        # T5 is long (2-3 hours)
        run_t5
        echo ""
        # Reporting and bootstrap
        run_t5_report
        echo ""
        run_t7
        echo ""
        print_decision_checklist
        ;;
    *)
        echo "Usage: bash run_phase0.sh [task]"
        echo "  t1          — Sanity check"
        echo "  t4          — Error propagation analysis"
        echo "  t5          — Oracle knockouts (all-steps)"
        echo "  t5-report   — Generate variant report"
        echo "  t7          — Bootstrap statistics"
        echo "  all         — Run full pipeline (default)"
        exit 1
        ;;
esac

echo ""
echo "========================================================================"
echo "PIPELINE SEGMENT COMPLETE"
echo "========================================================================"
