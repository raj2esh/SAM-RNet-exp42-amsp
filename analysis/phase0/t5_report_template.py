"""
T5 — Report Template
Generates separate tables for K and G variants with per-step rows.
"""
import os
import csv
import numpy as np
from pathlib import Path

def generate_t5_report():
    """Generate T5 report with K and G variants separated."""

    report = []
    report.append("="*100)
    report.append("T5 — Oracle Knockouts Results Report")
    report.append("="*100)
    report.append("")

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        report.append(f"\n{dataset}")
        report.append("="*100)

        csv_path = f"results/phase0/{dataset}/t5_knockout_results.csv"

        if not os.path.exists(csv_path):
            report.append(f"  CSV not found: {csv_path}")
            continue

        # Read T5 results
        data = {}
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for key in row:
                    if key == 'fname':
                        continue
                    if key not in data:
                        data[key] = []
                    try:
                        data[key].append(float(row[key]))
                    except:
                        pass

        # Separate base, K variants, G variants
        base_metrics = {m: data[f'base_{m}'] for m in ['Sm', 'wFm', 'MAE'] if f'base_{m}' in data}

        k_variants = ['K_oracle', 'K_random']
        g_variants = ['G_oracle', 'G_random']
        kg_variants = ['KG_oracle', 'KG_random']

        # K-Variants Table (Cascade Feedback)
        report.append("\nCascade Feedback Interventions (K-variants)")
        report.append("-" * 100)
        report.append(f"{'Variant':<15} {'Sm':<12} {'Δ Sm':<12} {'wFm':<12} {'Δ wFm':<12} {'MAE':<12} {'Δ MAE':<12}")
        report.append("-" * 100)

        for variant in k_variants:
            sm_vals = [data[f'{variant}_Sm'] for variant in [variant] if f'{variant}_Sm' in data][0] if f'{variant}_Sm' in data else []
            wfm_vals = [data[f'{variant}_wFm'] for variant in [variant] if f'{variant}_wFm' in data][0] if f'{variant}_wFm' in data else []
            mae_vals = [data[f'{variant}_MAE'] for variant in [variant] if f'{variant}_MAE' in data][0] if f'{variant}_MAE' in data else []

            if sm_vals:
                sm_mean = np.mean(sm_vals)
                wfm_mean = np.mean(wfm_vals) if wfm_vals else 0
                mae_mean = np.mean(mae_vals) if mae_vals else 0

                base_sm = np.mean(base_metrics.get('Sm', [0]))
                base_wfm = np.mean(base_metrics.get('wFm', [0]))
                base_mae = np.mean(base_metrics.get('MAE', [0]))

                delta_sm = sm_mean - base_sm if base_sm > 0 else 0
                delta_wfm = wfm_mean - base_wfm if base_wfm > 0 else 0
                delta_mae = mae_mean - base_mae if base_mae > 0 else 0

                report.append(f"{variant:<15} {sm_mean:.4f}     {delta_sm:+.4f}     {wfm_mean:.4f}     {delta_wfm:+.4f}     {mae_mean:.4f}     {delta_mae:+.4f}")

        # G-Variants Table (Decoder Gates)
        report.append("\nDecoder Gate Interventions (G-variants)")
        report.append("-" * 100)
        report.append(f"{'Variant':<15} {'Sm':<12} {'Δ Sm':<12} {'wFm':<12} {'Δ wFm':<12} {'MAE':<12} {'Δ MAE':<12}")
        report.append("-" * 100)

        for variant in g_variants:
            sm_vals = [data[f'{variant}_Sm'] for variant in [variant] if f'{variant}_Sm' in data][0] if f'{variant}_Sm' in data else []
            wfm_vals = [data[f'{variant}_wFm'] for variant in [variant] if f'{variant}_wFm' in data][0] if f'{variant}_wFm' in data else []
            mae_vals = [data[f'{variant}_MAE'] for variant in [variant] if f'{variant}_MAE' in data][0] if f'{variant}_MAE' in data else []

            if sm_vals:
                sm_mean = np.mean(sm_vals)
                wfm_mean = np.mean(wfm_vals) if wfm_vals else 0
                mae_mean = np.mean(mae_vals) if mae_vals else 0

                delta_sm = sm_mean - base_sm if base_sm > 0 else 0
                delta_wfm = wfm_mean - base_wfm if base_wfm > 0 else 0
                delta_mae = mae_mean - base_mae if base_mae > 0 else 0

                report.append(f"{variant:<15} {sm_mean:.4f}     {delta_sm:+.4f}     {wfm_mean:.4f}     {delta_wfm:+.4f}     {mae_mean:.4f}     {delta_mae:+.4f}")

        # KG-Variants Table (Combined)
        report.append("\nCombined Interventions (KG-variants)")
        report.append("-" * 100)
        report.append(f"{'Variant':<15} {'Sm':<12} {'Δ Sm':<12} {'wFm':<12} {'Δ wFm':<12} {'MAE':<12} {'Δ MAE':<12}")
        report.append("-" * 100)

        for variant in kg_variants:
            sm_vals = [data[f'{variant}_Sm'] for variant in [variant] if f'{variant}_Sm' in data][0] if f'{variant}_Sm' in data else []
            wfm_vals = [data[f'{variant}_wFm'] for variant in [variant] if f'{variant}_wFm' in data][0] if f'{variant}_wFm' in data else []
            mae_vals = [data[f'{variant}_MAE'] for variant in [variant] if f'{variant}_MAE' in data][0] if f'{variant}_MAE' in data else []

            if sm_vals:
                sm_mean = np.mean(sm_vals)
                wfm_mean = np.mean(wfm_vals) if wfm_vals else 0
                mae_mean = np.mean(mae_vals) if mae_vals else 0

                delta_sm = sm_mean - base_sm if base_sm > 0 else 0
                delta_wfm = wfm_mean - base_wfm if base_wfm > 0 else 0
                delta_mae = mae_mean - base_mae if base_mae > 0 else 0

                report.append(f"{variant:<15} {sm_mean:.4f}     {delta_sm:+.4f}     {wfm_mean:.4f}     {delta_wfm:+.4f}     {mae_mean:.4f}     {delta_mae:+.4f}")

        report.append("")
        report.append("Interpretation:")
        report.append("  - K_oracle > K_random: Cascade feedback targeting helps")
        report.append("  - G_oracle > G_random: Decoder gate targeting helps")
        report.append("  - *_oracle > base: Oracle gating improves (or harms if negative)")
        report.append("  - *_oracle > *_random: Targeting is effective")
        report.append("  - Oracle > base but oracle not >> random: Intervention hurts, targeting helps but not enough")

    return "\n".join(report)

if __name__ == '__main__':
    report = generate_t5_report()
    print(report)

    with open('results/phase0/T5_VARIANTS_REPORT.txt', 'w') as f:
        f.write(report)

    print("\n✓ T5 variants report saved")
