"""
Compare two comparison result folders and analyse ranking differences.

Usage:
    python compare_rankings.py <folder_old> <folder_new>

Example:
    python compare_rankings.py old_comparison_results _comparison_results_2026-04-06
"""
import pandas as pd
import numpy as np
import os


def load_rankings(folder):
    """Load all rankings_*.csv files from a folder into a dict of Series."""
    rankings = {}
    for fname in sorted(os.listdir(folder)):
        if fname.startswith('rankings_') and fname.endswith('.csv'):
            metric = fname.replace('rankings_', '').replace('.csv', '')
            df = pd.read_csv(os.path.join(folder, fname), index_col=0)
            rankings[metric] = df['Avg_Rank']
    return rankings


def load_comparisons(folder):
    """Load all comparison_*.csv files from a folder into a dict of DataFrames."""
    comparisons = {}
    for fname in sorted(os.listdir(folder)):
        if fname.startswith('comparison_') and fname.endswith('.csv'):
            metric = fname.replace('comparison_', '').replace('.csv', '')
            df = pd.read_csv(os.path.join(folder, fname), index_col=0)
            comparisons[metric] = df
    return comparisons


def compare_rankings(folder_old, folder_new):
    rankings_old = load_rankings(folder_old)
    rankings_new = load_rankings(folder_new)
    # comparisons_old = load_comparisons(folder_old)
    # comparisons_new = load_comparisons(folder_new)

    common_metrics = sorted(set(rankings_old) & set(rankings_new))
    if not common_metrics:
        print("No common metrics found between the two folders.")
        return

    print(f"\nComparing: {folder_old}  vs  {folder_new}")
    print(f"Common metrics: {len(common_metrics)}\n")

    # Per-metric ranking comparison
    summary_rows = []

    for metric in common_metrics:
        old = rankings_old[metric]
        new = rankings_new[metric]
        common_models = sorted(old.index.intersection(new.index))

        print(f"{'=' * 70}")
        print(f"  {metric.upper()}")
        print(f"{'=' * 70}")
        print(f"  {'Model':<20s}  {'Old Rank':>10s}  {'New Rank':>10s}  {'Change':>10s}")
        print(f"  {'-' * 60}")

        for model in sorted(common_models, key=lambda m: new[m]):
            old_r = old[model]
            new_r = new[model]
            diff = old_r - new_r  # positive = improved (lower rank is better)
            arrow = '+++' if diff > 1 else ('++' if diff > 0.5 else ('+' if diff > 0 else ('---' if diff < -1 else ('--' if diff < -0.5 else ('-' if diff < 0 else ' ')))))
            print(f"  {model:<20s}  {old_r:>10.2f}  {new_r:>10.2f}  {diff:>+10.2f}  {arrow}")

        # Models only in new
        new_only = set(new.index) - set(old.index)
        if new_only:
            print(f"\n  New models (only in {folder_new}):")
            for m in sorted(new_only, key=lambda x: new[x]):
                print(f"    {m:<20s}  rank: {new[m]:.2f}")

        # Models only in old
        old_only = set(old.index) - set(new.index)
        if old_only:
            print(f"\n  Removed models (only in {folder_old}):")
            for m in sorted(old_only, key=lambda x: old[x]):
                print(f"    {m:<20s}  rank: {old[m]:.2f}")

        # MLDynED-specific summary
        if 'MLDynED' in common_models:
            old_r = old['MLDynED']
            new_r = new['MLDynED']
            summary_rows.append({
                'metric': metric,
                'old_rank': old_r,
                'new_rank': new_r,
                'change': old_r - new_r,
            })

        print()

    # # Per-dataset score differences for MLDynED
    # print(f"\n{'#' * 70}")
    # print(f"  MLDynED SCORE CHANGES PER DATASET")
    # print(f"{'#' * 70}")
    #
    # for metric in common_metrics:
    #     old_comp = comparisons_old.get(metric)
    #     new_comp = comparisons_new.get(metric)
    #     if old_comp is None or new_comp is None:
    #         continue
    #     if 'MLDynED' not in old_comp.columns or 'MLDynED' not in new_comp.columns:
    #         continue
    #
    #     old_scores = old_comp['MLDynED'].drop('Avg_Rank', errors='ignore')
    #     new_scores = new_comp['MLDynED'].drop('Avg_Rank', errors='ignore')
    #     common_ds = sorted(old_scores.index.intersection(new_scores.index))
    #
    #     if not common_ds:
    #         continue
    #
    #     print(f"\n  {metric.upper()}")
    #     print(f"  {'Dataset':<25s}  {'Old':>10s}  {'New':>10s}  {'Diff':>10s}")
    #     print(f"  {'-' * 60}")
    #
    #     diffs = []
    #     for ds in common_ds:
    #         ov = old_scores[ds]
    #         nv = new_scores[ds]
    #         if pd.notna(ov) and pd.notna(nv):
    #             d = nv - ov
    #             diffs.append(d)
    #             print(f"  {ds:<25s}  {ov:>10.4f}  {nv:>10.4f}  {d:>+10.4f}")
    #
    #     if diffs:
    #         print(f"  {'AVERAGE':<25s}  {'':>10s}  {'':>10s}  {np.mean(diffs):>+10.4f}")

    # Overall MLDynED summary
    if summary_rows:
        print(f"\n{'#' * 70}")
        print(f"  MLDynED RANKING SUMMARY ACROSS ALL METRICS")
        print(f"{'#' * 70}")
        print(f"\n  {'Metric':<25s}  {'Old Rank':>10s}  {'New Rank':>10s}  {'Change':>10s}")
        print(f"  {'-' * 60}")
        for row in summary_rows:
            print(f"  {row['metric']:<25s}  {row['old_rank']:>10.2f}  {row['new_rank']:>10.2f}  {row['change']:>+10.2f}")

        avg_old = np.mean([r['old_rank'] for r in summary_rows])
        avg_new = np.mean([r['new_rank'] for r in summary_rows])
        avg_chg = np.mean([r['change'] for r in summary_rows])
        print(f"  {'-' * 60}")
        print(f"  {'OVERALL AVERAGE':<25s}  {avg_old:>10.2f}  {avg_new:>10.2f}  {avg_chg:>+10.2f}")

        improved = sum(1 for r in summary_rows if r['change'] > 0)
        worsened = sum(1 for r in summary_rows if r['change'] < 0)
        same = sum(1 for r in summary_rows if r['change'] == 0)
        print(f"\n  Improved: {improved}  |  Worsened: {worsened}  |  Same: {same}")


FOLDER_OLD = 'old_comparison_results'
FOLDER_NEW = 'comparison_results_2026-04-24'


def main():
    if not os.path.isdir(FOLDER_OLD):
        print(f"Error: '{FOLDER_OLD}' is not a directory")
        return
    if not os.path.isdir(FOLDER_NEW):
        print(f"Error: '{FOLDER_NEW}' is not a directory")
        return

    compare_rankings(FOLDER_OLD, FOLDER_NEW)


if __name__ == '__main__':
    main()
