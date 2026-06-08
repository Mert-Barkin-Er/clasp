import pandas as pd
import numpy as np
import os
from datetime import datetime

MLDYNED_RESULTS = 'results_realdata_20260510_002726.csv'
SOTA_DIR = 'sota_csvs'
OUTPUT_DIR = f'comparison_results_{datetime.now().strftime("%Y-%m-%d")}'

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

    sota_df = load_sota(sota_file)

    mldyned_df = pd.read_csv(MLDYNED_RESULTS)
    mldyned_df = mldyned_df.set_index('dataset')

    common_datasets = sota_df.index.intersection(mldyned_df.index)

    rows = []
    for ds in common_datasets:
        row = {'Dataset': ds}

        for algo in sota_df.columns:
            val = sota_df.loc[ds, algo]
            if pd.notna(val):
                row[algo] = val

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

    if higher_is_better:
        rankings = comparison_df.rank(axis=1, ascending=False, na_option='bottom')
    else:
        rankings = comparison_df.rank(axis=1, ascending=True, na_option='bottom')

    avg_rankings = rankings.mean().sort_values()


    avg_rank_row = rankings.mean()
    comparison_df.loc['Avg_Rank'] = avg_rank_row

    comparison_df.to_csv(os.path.join(OUTPUT_DIR, f'comparison_{metric_key}.csv'))
    avg_rankings.to_csv(os.path.join(OUTPUT_DIR, f'rankings_{metric_key}.csv'), header=['Avg_Rank'])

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
