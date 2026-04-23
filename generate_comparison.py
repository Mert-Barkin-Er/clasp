"""
Generate comparison table for a chosen metric, combining MLDynED results
with SOTA benchmark results from sota_csvs/.
Highlights best model per dataset and computes average rankings.
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime

# Configuration
MLDYNED_RESULTS = 'results_realdata_20260421_151147.csv'
SOTA_DIR = 'sota_csvs'
OUTPUT_DIR = f'comparison_results_{datetime.now().strftime("%Y-%m-%d")}'

# Mapping: metric key -> (sota_file, mldyned_column, higher_is_better)
METRICS = {
    'micro_f1':           ('micro_averaged_f1.csv',        'micro_f1',          True),
    'macro_f1':           ('macro_averaged_f1.csv',        'macro_f1',          True),
    'micro_precision':    ('micro_averaged_precision.csv', 'micro_precision',   True),
    'micro_recall':       ('micro_averaged_recall.csv',    'micro_recall',      True),
    'macro_precision':    ('macro_averaged_precision.csv', 'macro_precision',   True),
    'macro_recall':       ('macro_averaged_recall.csv',    'macro_recall',      True),
    'subset_accuracy':    ('subset_accuracy.csv',          'subset_accuracy',   True),
    'hamming_score':      ('hamming_score.csv',            'hamming_score',     True),
    'example_f1':         ('example_based_f1.csv',         'example_f1',        True),
    'example_precision':  ('example_based_precision.csv',  'example_precision', True),
    'example_recall':     ('example_based_recall.csv',     'example_recall',    True),
    'example_accuracy':   ('example_based_accuracy.csv',   'example_accuracy',  True),
}


def load_sota(sota_file):
    """Load a SOTA CSV (datasets as rows, algorithms as columns)."""
    df = pd.read_csv(os.path.join(SOTA_DIR, sota_file))
    first_col = df.columns[0]
    df = df.rename(columns={first_col: 'Dataset'})
    df = df[df['Dataset'] != 'Average']
    df = df.set_index('Dataset')
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


def run_comparison(metric_key):
    sota_file, mldyned_col, higher_is_better = METRICS[metric_key]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load SOTA results
    sota_df = load_sota(sota_file)

    # Load MLDynED results
    mldyned_df = pd.read_csv(MLDYNED_RESULTS)
    mldyned_df = mldyned_df.set_index('dataset')

    # Build combined comparison table using datasets present in both
    common_datasets = sota_df.index.intersection(mldyned_df.index)

    rows = []
    for ds in common_datasets:
        row = {'Dataset': ds}

        # SOTA algorithm values
        for algo in sota_df.columns:
            val = sota_df.loc[ds, algo]
            if pd.notna(val):
                row[algo] = val

        # MLDynED value
        if mldyned_col in mldyned_df.columns:
            val = mldyned_df.loc[ds, mldyned_col]
            if pd.notna(val):
                row['MLDynED'] = val

        rows.append(row)

    if not rows:
        print(f"No matching datasets found for {metric_key}")
        return

    comparison_df = pd.DataFrame(rows).set_index('Dataset')
    comparison_df = comparison_df.dropna(axis=1, how='all')

    # Rankings
    if higher_is_better:
        rankings = comparison_df.rank(axis=1, ascending=False, na_option='bottom')
    else:
        rankings = comparison_df.rank(axis=1, ascending=True, na_option='bottom')

    avg_rankings = rankings.mean().sort_values()

    # Highlighted version (best per dataset marked with *)
    # highlighted_df = comparison_df.copy().astype(object)
    # for idx in comparison_df.index:
    #     row = comparison_df.loc[idx].dropna()
    #     if len(row) > 0:
    #         best = row.idxmax() if higher_is_better else row.idxmin()
    #         for col in highlighted_df.columns:
    #             val = comparison_df.loc[idx, col]
    #             if pd.notna(val):
    #                 highlighted_df.loc[idx, col] = f'{val:.4f}*' if col == best else f'{val:.4f}'

    # Append average rank row
    avg_rank_row = rankings.mean()
    comparison_df.loc['Avg_Rank'] = avg_rank_row
    # highlighted_df.loc['Avg_Rank'] = avg_rank_row.apply(lambda x: f'{x:.2f}')

    # Save
    comparison_df.to_csv(os.path.join(OUTPUT_DIR, f'comparison_{metric_key}.csv'))
    # highlighted_df.to_csv(os.path.join(OUTPUT_DIR, f'comparison_{metric_key}_highlighted.csv'))
    avg_rankings.to_csv(os.path.join(OUTPUT_DIR, f'rankings_{metric_key}.csv'), header=['Avg_Rank'])

    # Print summary
    direction = 'higher is better' if higher_is_better else 'lower is better'
    print(f"\n{'=' * 60}")
    print(f"  {metric_key.upper()} ({direction})")
    print(f"  {len(comparison_df)} datasets, {len(comparison_df.columns)} algorithms")
    print(f"{'=' * 60}")

    print(f"\nAverage rankings:")
    for model, rank in avg_rankings.items():
        print(f"  {model:20s}  {rank:.2f}")

    print(f"\nBest model per dataset:")
    for idx in comparison_df.index:
        row = comparison_df.loc[idx].dropna()
        if len(row) > 0:
            best = row.idxmax() if higher_is_better else row.idxmin()
            print(f"  {idx:25s}  {best:15s}  {row[best]:.4f}")

    print(f"\nFiles saved to {OUTPUT_DIR}/")


def main():
    for metric_key in sorted(METRICS.keys()):
        run_comparison(metric_key)


if __name__ == '__main__':
    main()
