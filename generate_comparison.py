import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MLDYNED_RESULTS_PATTERNS = (
    'results_twostage_realdata_*.csv',
    'results_legacy_realdata_*.csv',
    'results_realdata_*.csv',
)
MODEL_NAME = 'TwoStageMLDynED'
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
    'ranking_loss':       ('ranking_loss.csv',              'ranking_loss',      False),
    'average_precision':  ('average_precision.csv',         'average_precision', True),
}


def friedman_nemenyi(values, alpha=0.05):
    """Return complete-case Friedman and Nemenyi statistics.

    Rows are datasets and columns are algorithms. Higher values are assumed
    better; reversing every rank for a lower-is-better metric leaves the
    Friedman statistic and pairwise rank distances unchanged.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    frame = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce")
    complete = frame.dropna(axis=0, how="any")
    n_datasets, n_models = complete.shape
    if n_datasets < 2 or n_models < 3:
        return {
            "n_datasets": int(n_datasets),
            "n_models": int(n_models),
            "friedman_statistic": np.nan,
            "friedman_pvalue": np.nan,
            "friedman_reject": False,
            "nemenyi_alpha": float(alpha),
            "critical_difference": np.nan,
            "average_ranks": pd.Series(dtype=float),
            "pairwise": pd.DataFrame(),
        }

    statistic, pvalue = friedmanchisquare(*(
        complete[column].to_numpy(dtype=float)
        for column in complete.columns
    ))
    ranks = complete.rank(axis=1, ascending=False, method="average")
    average_ranks = ranks.mean(axis=0)
    q_alpha = float(
        studentized_range.ppf(1.0 - alpha, n_models, np.inf)
        / np.sqrt(2.0)
    )
    critical_difference = q_alpha * np.sqrt(
        n_models * (n_models + 1.0) / (6.0 * n_datasets)
    )
    global_reject = bool(pvalue < alpha)
    pairwise_rows = []
    columns = list(complete.columns)
    for left_index, left in enumerate(columns[:-1]):
        for right in columns[left_index + 1:]:
            difference = abs(float(average_ranks[left] - average_ranks[right]))
            exceeds_cd = bool(difference > critical_difference)
            pairwise_rows.append({
                "model_a": left,
                "model_b": right,
                "rank_difference": difference,
                "critical_difference": float(critical_difference),
                "rank_separation_exceeds_cd": exceeds_cd,
                "friedman_reject": global_reject,
                "significant": bool(global_reject and exceeds_cd),
            })
    return {
        "n_datasets": int(n_datasets),
        "n_models": int(n_models),
        "friedman_statistic": float(statistic),
        "friedman_pvalue": float(pvalue),
        "friedman_reject": global_reject,
        "nemenyi_alpha": float(alpha),
        "critical_difference": float(critical_difference),
        "average_ranks": average_ranks,
        "pairwise": pd.DataFrame(pairwise_rows),
    }


def _results_file_sort_key(path):
    parsed = _results_file_timestamp(path)
    if parsed is not None:
        return 1, parsed, os.path.getmtime(path), os.path.basename(path)
    return 0, datetime.min, os.path.getmtime(path), os.path.basename(path)


def _results_file_timestamp(path):
    name = os.path.basename(path)
    timestamp = name.replace('.csv', '')
    for prefix in (
        'results_twostage_realdata_',
        'results_legacy_realdata_',
        'results_realdata_',
    ):
        if timestamp.startswith(prefix):
            timestamp = timestamp[len(prefix):]
            break
    try:
        return datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
    except ValueError:
        return None


def latest_mldyned_results(search_dir=PROJECT_DIR):
    candidates = []
    for pattern in MLDYNED_RESULTS_PATTERNS:
        candidates.extend(glob.glob(os.path.join(search_dir, pattern)))
    if not candidates:
        raise FileNotFoundError(
            "No result files found matching %s"
            % ", ".join(MLDYNED_RESULTS_PATTERNS)
        )
    return max(candidates, key=_results_file_sort_key)


def result_model_name(results_df, results_path):
    if 'model' in results_df.columns:
        values = results_df['model'].dropna().astype(str).unique()
        if len(values) == 1:
            return values[0]
    if os.path.basename(results_path).startswith('results_twostage_'):
        return MODEL_NAME
    return 'MLDynED'


def result_display_name(results_df, results_path, include_variant=False):
    model_name = result_model_name(results_df, results_path)
    if include_variant and 'variant' in results_df.columns:
        variants = results_df['variant'].dropna().astype(str).unique()
        if len(variants) == 1:
            return "%s:%s" % (model_name, variants[0])
    return model_name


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
                   output_dir=None, additional_results=None):
    sota_file, mldyned_col, higher_is_better = METRICS[metric_key]
    mldyned_results = resolve_mldyned_results(mldyned_results)
    output_dir = resolve_output_dir(output_dir, mldyned_results)

    os.makedirs(output_dir, exist_ok=True)

    result_paths = [mldyned_results]
    result_paths.extend(additional_results or [])
    result_paths = list(dict.fromkeys(os.path.abspath(path) for path in result_paths))

    frames = []
    sota_path = os.path.join(sota_dir, sota_file)
    if os.path.isfile(sota_path):
        frames.append(load_sota(sota_file, sota_dir))
    else:
        print("No SOTA table for %s; comparing supplied result files only." % (
            metric_key
        ))

    used_names = set()
    for result_path in result_paths:
        result_df = pd.read_csv(result_path)
        if 'dataset' not in result_df.columns:
            raise ValueError("result file has no dataset column: %s" % result_path)
        if mldyned_col not in result_df.columns:
            raise ValueError(
                "result file has no %s column: %s"
                % (mldyned_col, result_path)
            )
        if result_df['dataset'].duplicated().any():
            raise ValueError(
                "result file contains duplicate datasets: %s" % result_path
            )
        display_name = result_display_name(
            result_df, result_path, include_variant=len(result_paths) > 1
        )
        if display_name in used_names:
            display_name = "%s@%s" % (
                display_name, os.path.splitext(os.path.basename(result_path))[0]
            )
        used_names.add(display_name)
        series = pd.to_numeric(
            result_df.set_index('dataset')[mldyned_col], errors='coerce'
        ).rename(display_name)
        frames.append(series)

    comparison_df = pd.concat(frames, axis=1, join='outer')
    comparison_df = comparison_df.dropna(axis=0, how='all')
    comparison_df = comparison_df.dropna(axis=1, how='all')
    if comparison_df.empty:
        print(f"No metric values found for {metric_key}")
        return

    metric_values = comparison_df.copy()
    if higher_is_better:
        rankings = metric_values.rank(axis=1, ascending=False, na_option='keep')
    else:
        rankings = metric_values.rank(axis=1, ascending=True, na_option='keep')

    avg_rankings = rankings.mean().sort_values()

    # Friedman/Nemenyi use complete dataset blocks. Rank-direction does not
    # change either statistic, so invert lower-is-better values for one helper.
    statistical_values = metric_values if higher_is_better else -metric_values
    statistical = friedman_nemenyi(statistical_values)
    pd.DataFrame([{
        "n_datasets": statistical["n_datasets"],
        "n_models": statistical["n_models"],
        "friedman_statistic": statistical["friedman_statistic"],
        "friedman_pvalue": statistical["friedman_pvalue"],
        "friedman_reject": statistical["friedman_reject"],
        "nemenyi_alpha": statistical["nemenyi_alpha"],
        "critical_difference": statistical["critical_difference"],
    }]).to_csv(
        os.path.join(output_dir, f'statistics_{metric_key}.csv'), index=False
    )
    if not statistical["pairwise"].empty:
        statistical["pairwise"].to_csv(
            os.path.join(output_dir, f'nemenyi_{metric_key}.csv'), index=False
        )

    avg_rank_row = rankings.mean()
    comparison_df.loc['Avg_Rank'] = avg_rank_row

    comparison_df.to_csv(os.path.join(output_dir, f'comparison_{metric_key}.csv'))
    avg_rankings.to_csv(os.path.join(output_dir, f'rankings_{metric_key}.csv'), header=['Avg_Rank'])

    direction = 'higher is better' if higher_is_better else 'lower is better'
    print(f"\n{'=' * 60}")
    print(f"  {metric_key.upper()} ({direction})")
    print(f"  {len(metric_values)} datasets, {len(metric_values.columns)} algorithms")
    print(f"{'=' * 60}")

    print(f"\nAverage rankings:")
    for model, rank in avg_rankings.items():
        print(f"  {model:20s}  {rank:.2f}")

    print(f"\nBest model per dataset:")
    for idx in metric_values.index:
        row = metric_values.loc[idx].dropna()
        if len(row) > 0:
            best = row.idxmax() if higher_is_better else row.idxmin()
            print(f"  {idx:25s}  {best:15s}  {row[best]:.4f}")

    if np.isfinite(statistical["friedman_pvalue"]):
        print(
            "\nFriedman: chi-square=%.4f, p=%.6g; Nemenyi CD=%.4f "
            "(%d complete datasets)"
            % (
                statistical["friedman_statistic"],
                statistical["friedman_pvalue"],
                statistical["critical_difference"],
                statistical["n_datasets"],
            )
        )

    print(f"\nFiles saved to {output_dir}/")


def generate_comparisons(mldyned_results=None, sota_dir=SOTA_DIR,
                         output_dir=None, additional_results=None):
    mldyned_results = resolve_mldyned_results(mldyned_results)
    output_dir = resolve_output_dir(output_dir, mldyned_results)
    selected = pd.read_csv(mldyned_results, nrows=10)
    model_name = result_model_name(selected, mldyned_results)
    print(f"Using {model_name} results: {mldyned_results}")
    for path in additional_results or []:
        print(f"Including additional results: {path}")
    print(f"Writing comparisons to: {output_dir}")

    for metric_key in sorted(METRICS.keys()):
        run_comparison(
            metric_key, mldyned_results, sota_dir, output_dir,
            additional_results=additional_results,
        )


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

        tracked_model = next(
            (name for name in (MODEL_NAME, 'MLDynED') if name in common_models),
            None
        )
        if tracked_model is not None:
            old_r = old[tracked_model]
            new_r = new[tracked_model]
            summary_rows.append({
                'metric': metric,
                'model': tracked_model,
                'old_rank': old_r,
                'new_rank': new_r,
                'change': old_r - new_r,
            })

        print()

    if summary_rows:
        tracked_names = sorted({row['model'] for row in summary_rows})
        summary_label = (
            tracked_names[0] if len(tracked_names) == 1 else 'TRACKED MODELS'
        )
        print(f"\n{'#' * 70}")
        print(f"  {summary_label} RANKING SUMMARY ACROSS ALL METRICS")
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
        help=(
            'Defaults to the latest two-stage, legacy, or historical '
            'real-data result file by filename timestamp.'
        )
    )
    parser.add_argument(
        '--additional-results', action='append', default=None,
        help=(
            'Additional legacy or ablation result CSV; repeat as needed. '
            'This enables joint Friedman/Nemenyi tests for ranking metrics '
            'without bundled SOTA tables.'
        ),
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
        generate_comparisons(
            mldyned_results, args.sota_dir, output_dir,
            additional_results=args.additional_results,
        )

    if args.mode in ('compare', 'both'):
        new_dir = args.new_dir or output_dir

        if not (_valid_dir(args.old_dir) and _valid_dir(new_dir)):
            return

        compare_rankings(args.old_dir, new_dir)


if __name__ == '__main__':
    main()
