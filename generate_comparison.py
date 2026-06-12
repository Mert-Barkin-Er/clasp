import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MLDYNED_RESULTS_PATTERN = 'results_realdata_*.csv'
SOTA_DIR = os.path.join(PROJECT_DIR, 'sota_csvs')
FOLDER_OLD = os.path.join(PROJECT_DIR, 'old_comparison_results')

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


def _results_file_sort_key(path):
    parsed = _results_file_timestamp(path)
    if parsed is not None:
        return 1, parsed, os.path.getmtime(path), os.path.basename(path)
    return 0, datetime.min, os.path.getmtime(path), os.path.basename(path)


def _results_file_timestamp(path):
    name = os.path.basename(path)
    timestamp = name.replace('results_realdata_', '').replace('.csv', '')
    try:
        return datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
    except ValueError:
        return None


def latest_mldyned_results(search_dir=PROJECT_DIR):
    pattern = os.path.join(search_dir, MLDYNED_RESULTS_PATTERN)
    candidates = glob.glob(pattern)
    if not candidates:
        raise FileNotFoundError(f"No files found matching {pattern}")
    return max(candidates, key=_results_file_sort_key)


def resolve_mldyned_results(mldyned_results=None):
    if mldyned_results:
        return mldyned_results
    return latest_mldyned_results()


def default_output_dir_for_results(mldyned_results):
    parsed = _results_file_timestamp(mldyned_results)
    if parsed is None:
        parsed = datetime.now()
    base_dir = os.path.dirname(os.path.abspath(mldyned_results)) or PROJECT_DIR
    return os.path.join(base_dir, f'comparison_results_{parsed.strftime("%Y-%m-%d")}')


def resolve_output_dir(output_dir=None, mldyned_results=None):
    if output_dir:
        return output_dir
    mldyned_results = resolve_mldyned_results(mldyned_results)
    return default_output_dir_for_results(mldyned_results)


def load_sota(sota_file, sota_dir=SOTA_DIR):
    df = pd.read_csv(os.path.join(sota_dir, sota_file))
    first_col = df.columns[0]
    df = df.rename(columns={first_col: 'Dataset'})
    df = df[df['Dataset'] != 'Average']
    df = df.set_index('Dataset')
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


def run_comparison(metric_key, mldyned_results=None, sota_dir=SOTA_DIR,
                   output_dir=None):
    sota_file, mldyned_col, higher_is_better = METRICS[metric_key]
    mldyned_results = resolve_mldyned_results(mldyned_results)
    output_dir = resolve_output_dir(output_dir, mldyned_results)

    os.makedirs(output_dir, exist_ok=True)

    sota_df = load_sota(sota_file, sota_dir)

    mldyned_df = pd.read_csv(mldyned_results)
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

    comparison_df.to_csv(os.path.join(output_dir, f'comparison_{metric_key}.csv'))
    avg_rankings.to_csv(os.path.join(output_dir, f'rankings_{metric_key}.csv'), header=['Avg_Rank'])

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

    print(f"\nFiles saved to {output_dir}/")


def generate_comparisons(mldyned_results=None, sota_dir=SOTA_DIR,
                         output_dir=None):
    mldyned_results = resolve_mldyned_results(mldyned_results)
    output_dir = resolve_output_dir(output_dir, mldyned_results)
    print(f"Using MLDynED results: {mldyned_results}")
    print(f"Writing comparisons to: {output_dir}")

    for metric_key in sorted(METRICS.keys()):
        run_comparison(metric_key, mldyned_results, sota_dir, output_dir)


def load_rankings(folder):
    rankings = {}
    for fname in sorted(os.listdir(folder)):
        if fname.startswith('rankings_') and fname.endswith('.csv'):
            metric = fname.replace('rankings_', '').replace('.csv', '')
            df = pd.read_csv(os.path.join(folder, fname), index_col=0)
            rankings[metric] = df['Avg_Rank']
    return rankings


def load_comparisons(folder):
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

    common_metrics = sorted(set(rankings_old) & set(rankings_new))
    if not common_metrics:
        print("No common metrics found between the two folders.")
        return

    print(f"\nComparing: {folder_old}  vs  {folder_new}")
    print(f"Common metrics: {len(common_metrics)}\n")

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
            diff = old_r - new_r
            arrow = (
                '+++' if diff > 1 else
                '++' if diff > 0.5 else
                '+' if diff > 0 else
                '---' if diff < -1 else
                '--' if diff < -0.5 else
                '-' if diff < 0 else
                ' '
            )
            print(f"  {model:<20s}  {old_r:>10.2f}  {new_r:>10.2f}  {diff:>+10.2f}  {arrow}")

        new_only = set(new.index) - set(old.index)
        if new_only:
            print(f"\n  New models (only in {folder_new}):")
            for model in sorted(new_only, key=lambda x: new[x]):
                print(f"    {model:<20s}  rank: {new[model]:.2f}")

        old_only = set(old.index) - set(new.index)
        if old_only:
            print(f"\n  Removed models (only in {folder_old}):")
            for model in sorted(old_only, key=lambda x: old[x]):
                print(f"    {model:<20s}  rank: {old[model]:.2f}")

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

    if summary_rows:
        print(f"\n{'#' * 70}")
        print(f"  MLDynED RANKING SUMMARY ACROSS ALL METRICS")
        print(f"{'#' * 70}")
        print(f"\n  {'Metric':<25s}  {'Old Rank':>10s}  {'New Rank':>10s}  {'Change':>10s}")
        print(f"  {'-' * 60}")
        for row in summary_rows:
            print(
                f"  {row['metric']:<25s}  {row['old_rank']:>10.2f}  "
                f"{row['new_rank']:>10.2f}  {row['change']:>+10.2f}"
            )

        avg_old = np.mean([row['old_rank'] for row in summary_rows])
        avg_new = np.mean([row['new_rank'] for row in summary_rows])
        avg_chg = np.mean([row['change'] for row in summary_rows])
        print(f"  {'-' * 60}")
        print(f"  {'OVERALL AVERAGE':<25s}  {avg_old:>10.2f}  {avg_new:>10.2f}  {avg_chg:>+10.2f}")

        improved = sum(1 for row in summary_rows if row['change'] > 0)
        worsened = sum(1 for row in summary_rows if row['change'] < 0)
        same = sum(1 for row in summary_rows if row['change'] == 0)
        print(f"\n  Improved: {improved}  |  Worsened: {worsened}  |  Same: {same}")


def _valid_dir(path):
    if os.path.isdir(path):
        return True
    print(f"Error: '{path}' is not a directory")
    return False


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate comparison CSVs and compare ranking folders.'
    )
    parser.add_argument(
        '--mode',
        choices=['generate', 'compare', 'both'],
        default='both',
        help='Default is both: generate comparison files, then compare the generated folder.'
    )
    parser.add_argument(
        '--mldyned-results',
        default=None,
        help='Defaults to the latest results_realdata_*.csv file by filename timestamp.'
    )
    parser.add_argument('--sota-dir', default=SOTA_DIR)
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Defaults to comparison_results_YYYY-MM-DD from the selected results file.'
    )
    parser.add_argument('--old-dir', default=FOLDER_OLD)
    parser.add_argument(
        '--new-dir',
        default=None,
        help='Folder to compare against old-dir. Defaults to the resolved output folder.'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    mldyned_results = resolve_mldyned_results(args.mldyned_results)
    output_dir = resolve_output_dir(args.output_dir, mldyned_results)

    if args.mode in ('generate', 'both'):
        generate_comparisons(mldyned_results, args.sota_dir, output_dir)

    if args.mode in ('compare', 'both'):
        new_dir = args.new_dir or output_dir

        if not (_valid_dir(args.old_dir) and _valid_dir(new_dir)):
            return

        compare_rankings(args.old_dir, new_dir)


if __name__ == '__main__':
    main()
