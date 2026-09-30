"""
T7 Final — Bootstrap with Contrasts
Computes:
  1. Δ vs base for all variants (Sm, wFm, MAE)
  2. Paired contrasts (same resampled indices):
     - G_oracle - G_random
     - K_oracle - K_random
     - KG_oracle - KG_random
     - G_oracle - G_soften_oracle
     - G_entropy - base
     - G_entropy - G_random
  3. G_oracle flip statistics per dataset
"""
import os
import sys
import numpy as np
import csv

def bootstrap_ci(values_variant, values_base, n_resamples=10000, seed=0):
    """Paired bootstrap CI for variant - base difference."""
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

def bootstrap_contrast(values_a, values_b, n_resamples=10000, seed=0):
    """Paired contrast: A - B using same resampled indices."""
    np.random.seed(seed)
    values_diff = np.array(values_a) - np.array(values_b)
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

def run_t7_final(dataset_name, results_dir='results/phase0'):
    """Run final T7 with vs-base and contrasts."""
    print(f"\n{'='*100}")
    print(f"T7 Final — {dataset_name}")
    print(f"{'='*100}")

    csv_path = os.path.join(results_dir, dataset_name, 't5_knockout_results.csv')

    if not os.path.exists(csv_path):
        print(f"⚠ {csv_path} not found.")
        return None

    variants = [
        'K_oracle', 'K_random',
        'G_oracle', 'G_random', 'G_soften_oracle', 'G_entropy',
        'KG_oracle', 'KG_random'
    ]
    metrics = ['Sm', 'wFm', 'MAE']

    # Load scores
    all_cols = ['base'] + variants
    scores = {col: [] for col in all_cols + [f"{v}_{m}" for v in all_cols for m in metrics]}

    try:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in scores.keys():
                    if col in row and row[col]:
                        try:
                            scores[col].append(float(row[col]))
                        except:
                            pass
    except FileNotFoundError:
        print(f"✗ Could not load {csv_path}")
        return None

    # Part 1: Δ vs base
    print(f"\n{'Part 1: Δ vs Base (all variants)'}")
    print(f"\n{'Metric':<8} {'Variant':<20} {'Δ Mean':<12} {'95% CI':<30} {'Excl 0?':<8}")
    print("-" * 90)

    vs_base_results = {}
    for metric in metrics:
        base_col = f"base_{metric}"
        if base_col not in scores or len(scores[base_col]) == 0:
            continue

        vs_base_results[metric] = {}
        base_values = scores[base_col]

        for variant in variants:
            variant_col = f"{variant}_{metric}"
            if variant_col not in scores or len(scores[variant_col]) == 0:
                continue

            variant_values = scores[variant_col]
            mean_diff, ci_lower, ci_upper = bootstrap_ci(variant_values, base_values, n_resamples=10000, seed=0)
            excludes_zero = "yes" if (ci_lower > 0 or ci_upper < 0) else "no"
            ci_str = f"[{ci_lower:+.4f}, {ci_upper:+.4f}]"

            vs_base_results[metric][variant] = {'mean': mean_diff, 'ci_lo': ci_lower, 'ci_hi': ci_upper}
            print(f"{metric:<8} {variant:<20} {mean_diff:+.4f}      {ci_str:<30} {excludes_zero:<8}")

    # Part 2: Paired contrasts
    print(f"\n{'='*100}")
    print(f"{'Part 2: Paired Contrasts (A - B, same resampled indices)'}")
    print(f"{'='*100}")

    contrast_pairs = [
        ('G_oracle', 'G_random', 'G_oracle - G_random'),
        ('K_oracle', 'K_random', 'K_oracle - K_random'),
        ('KG_oracle', 'KG_random', 'KG_oracle - KG_random'),
        ('G_oracle', 'G_soften_oracle', 'G_oracle - G_soften_oracle'),
        ('G_entropy', 'base', 'G_entropy - base'),
        ('G_entropy', 'G_random', 'G_entropy - G_random'),
    ]

    print(f"\n{'Contrast':<35} {'Metric':<8} {'Δ Mean':<12} {'95% CI':<30} {'Excl 0?':<8}")
    print("-" * 100)

    for var_a, var_b, label in contrast_pairs:
        for metric in metrics:
            col_a = f"{var_a}_{metric}" if var_a != 'base' else f"base_{metric}"
            col_b = f"{var_b}_{metric}" if var_b != 'base' else f"base_{metric}"

            if col_a not in scores or col_b not in scores or len(scores[col_a]) == 0 or len(scores[col_b]) == 0:
                continue

            values_a = scores[col_a]
            values_b = scores[col_b]

            mean_diff, ci_lower, ci_upper = bootstrap_contrast(values_a, values_b, n_resamples=10000, seed=0)
            excludes_zero = "yes" if (ci_lower > 0 or ci_upper < 0) else "no"
            ci_str = f"[{ci_lower:+.4f}, {ci_upper:+.4f}]"

            print(f"{label:<35} {metric:<8} {mean_diff:+.4f}      {ci_str:<30} {excludes_zero:<8}")

    # Part 3: G_oracle flip statistics and mask shares
    print(f"\n{'='*100}")
    print(f"{'Part 3: G_oracle Flip Statistics & Mask Shares'}")
    print(f"{'='*100}")

    flip_wrong_to_right = []
    flip_right_to_wrong = []
    net_fixed = []
    g_oracle_mask_share = []
    g_entropy_mask_share = []

    try:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'G_oracle_wrong_to_right' in row and row['G_oracle_wrong_to_right']:
                    try:
                        flip_wrong_to_right.append(float(row['G_oracle_wrong_to_right']))
                        flip_right_to_wrong.append(float(row.get('G_oracle_right_to_wrong', 0)))
                        net_fixed.append(float(row.get('G_oracle_net_fixed', 0)))
                    except:
                        pass
                if 'G_oracle_mask_share' in row and row['G_oracle_mask_share']:
                    try:
                        g_oracle_mask_share.append(float(row['G_oracle_mask_share']))
                    except:
                        pass
                if 'G_entropy_mask_share' in row and row['G_entropy_mask_share']:
                    try:
                        g_entropy_mask_share.append(float(row['G_entropy_mask_share']))
                    except:
                        pass
    except:
        pass

    if flip_wrong_to_right:
        print(f"\nG_oracle flip statistics ({len(flip_wrong_to_right)} images):")
        print(f"  Wrong→Right (share of base-wrong):  {np.mean(flip_wrong_to_right):.4f}")
        print(f"  Right→Wrong (share of base-right):  {np.mean(flip_right_to_wrong):.4f}")
        print(f"  Net fixed (wrong-right-wrong/base-wrong): {np.mean(net_fixed):.4f}")
        if g_oracle_mask_share:
            print(f"  Mask share (% gates applied):       {np.mean(g_oracle_mask_share):.4f}")
    else:
        print(f"⚠ Flip statistics not found in CSV")

    if g_entropy_mask_share:
        print(f"\nG_entropy mask share ({len(g_entropy_mask_share)} images):")
        print(f"  Mask share (% gates applied):       {np.mean(g_entropy_mask_share):.4f}")

    return {'vs_base': vs_base_results, 'flips': (flip_wrong_to_right, flip_right_to_wrong, net_fixed), 'mask_shares': (g_oracle_mask_share, g_entropy_mask_share)}

def main():
    print("=" * 100)
    print("T7 FINAL — Bootstrap with Contrasts (10k resamples, seed 0)")
    print("=" * 100)

    all_results = {}
    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        result = run_t7_final(dataset)
        if result:
            all_results[dataset] = result

    # Summary of flip statistics and mask shares across datasets
    if all_results:
        print(f"\n{'='*100}")
        print(f"{'G_oracle Flip & Mask Summary Across Datasets'}")
        print(f"{'='*100}")
        print(f"\n{'Dataset':<15} {'Wrong→Right':<15} {'Right→Wrong':<15} {'Net Fixed':<15} {'Mask Share':<15}")
        print("-" * 80)
        for dataset in ['CAMO', 'COD10K', 'NC4K']:
            if dataset in all_results:
                w2r, r2w, net = all_results[dataset]['flips']
                mask_o, mask_e = all_results[dataset].get('mask_shares', ([], []))
                if w2r:
                    print(f"{dataset:<15} {np.mean(w2r):.4f}      {np.mean(r2w):.4f}      {np.mean(net):.4f}      {np.mean(mask_o):.4f}")

        print(f"\n{'Dataset':<15} {'G_entropy Mask Share':<30}")
        print("-" * 50)
        for dataset in ['CAMO', 'COD10K', 'NC4K']:
            if dataset in all_results:
                mask_o, mask_e = all_results[dataset].get('mask_shares', ([], []))
                if mask_e:
                    print(f"{dataset:<15} {np.mean(mask_e):.4f}")

if __name__ == '__main__':
    main()
    print(f"\n{'='*100}")
    print("T7 FINAL COMPLETE")
    print(f"{'='*100}")
