"""
T7 — Bootstrap Statistics
Paired bootstrap (10k resamples, seed 0) for T5 variants vs base inference.
Reports mean difference and 95% CI for Sm, wFm, MAE per dataset.
"""
import os
import sys
import numpy as np
import csv
from pathlib import Path

def bootstrap_ci(values_variant, values_base, n_resamples=10000, seed=0):
    """
    Paired bootstrap CI for variant - base difference.
    Returns: (mean_diff, ci_lower, ci_upper)
    """
    np.random.seed(seed)

    values_diff = np.array(values_variant) - np.array(values_base)
    n = len(values_diff)

    bootstrap_diffs = []
    for _ in range(n_resamples):
        indices = np.random.choice(n, size=n, replace=True)
        bootstrap_diff = np.mean(values_diff[indices])
        bootstrap_diffs.append(bootstrap_diff)

    mean_diff = np.mean(values_diff)
    ci_lower = np.percentile(bootstrap_diffs, 2.5)
    ci_upper = np.percentile(bootstrap_diffs, 97.5)

    return mean_diff, ci_lower, ci_upper

def load_per_image_scores(csv_path, variant_cols):
    """Load per-image scores from T5 CSV."""
    scores = {col: [] for col in variant_cols}

    try:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in variant_cols:
                    if col in row:
                        scores[col].append(float(row[col]))
    except FileNotFoundError:
        return None

    return scores

def run_bootstrap_for_dataset(dataset_name, results_dir='results/phase0'):
    """Run bootstrap analysis for a dataset."""
    print(f"\n{'='*80}")
    print(f"T7 Bootstrap — {dataset_name}")
    print(f"{'='*80}")

    # Expected per-image scores CSV from T5
    # (This will exist after T5 runs full knockouts)
    csv_path = os.path.join(results_dir, dataset_name, 't5_knockout_results.csv')

    if not os.path.exists(csv_path):
        print(f"⚠ {csv_path} not found. Skipping (T5 must run first).")
        return None

    # Variant columns from T5 output
    variants = [
        'K_oracle', 'K_random',
        'G_oracle', 'G_random',
        'KG_oracle', 'KG_random'
    ]
    metrics = ['Sm', 'wFm', 'MAE']

    # Load all scores (T5 format: variant_Sm, variant_wFm, variant_MAE)
    all_cols = ['base'] + variants
    metric_cols = [f"{v}_{m}" for m in metrics for v in all_cols]

    scores = load_per_image_scores(csv_path, metric_cols)

    if scores is None:
        print(f"⚠ Could not load {csv_path}")
        return None

    # Bootstrap for each variant and metric
    print(f"\n{'Metric':<8} {'Variant':<15} {'Δ Mean':<12} {'95% CI':<30} {'Excludes 0?':<12}")
    print("-" * 80)

    results = {}
    for metric in metrics:
        base_col = f"base_{metric}"
        if base_col not in scores or len(scores[base_col]) == 0:
            continue

        results[metric] = {}
        base_values = scores[base_col]

        for variant in variants:
            variant_col = f"{variant}_{metric}"
            if variant_col not in scores or len(scores[variant_col]) == 0:
                continue

            variant_values = scores[variant_col]

            mean_diff, ci_lower, ci_upper = bootstrap_ci(
                variant_values, base_values, n_resamples=10000, seed=0
            )

            excludes_zero = "yes" if (ci_lower > 0 or ci_upper < 0) else "no"
            ci_str = f"[{ci_lower:+.4f}, {ci_upper:+.4f}]"

            results[metric][variant] = {
                'mean_diff': mean_diff,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'excludes_zero': excludes_zero
            }

            print(f"{metric:<8} {variant:<15} {mean_diff:+.4f}      {ci_str:<30} {excludes_zero:<12}")

    return results

def main():
    print("=" * 80)
    print("T7 — Bootstrap Statistics (paired bootstrap, 10k resamples)")
    print("=" * 80)

    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        result = run_bootstrap_for_dataset(dataset)
        if result is None:
            print(f"Skipped {dataset}")

if __name__ == '__main__':
    main()
    print(f"\n{'='*80}")
    print("T7 COMPLETE")
    print(f"{'='*80}")
