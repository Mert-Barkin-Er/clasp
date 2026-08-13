"""Reproducible random hyperparameter sweeps for TwoStageMLDynED.

The active model has no single sliding ``window_size``. Its dependency and
gate memory use exponential decay (half-life = 1 / cooccurrence_decay), while
adaptive label thresholds use the explicit ``threshold_history_size`` window.
This runner exposes both kinds of memory alongside the main learning,
partitioning, and decision parameters.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime
import hashlib
import io
import json
import math
import os
import random
import time

import pandas as pd

from dyned_arff_stream import inspect_arff_schema
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from main_realdata import run_experiment_realdata


SCHEMA_VERSION = 2
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_PATH = os.path.join(PROJECT_DIR, "datasets")
DEFAULT_DATASETS = ("Emotions", "Yeast", "Enron", "Scene")

OBJECTIVE_DIRECTIONS = {
    "micro_f1": "max",
    "macro_f1": "max",
    "example_f1": "max",
    "hamming_score": "max",
    "subset_accuracy": "max",
    "average_precision": "max",
    "ranking_loss": "min",
    "label_miss_rate": "min",
    "scoring_fraction_of_flat": "min",
    "training_fraction_of_flat": "min",
}

SUMMARY_METRICS = (
    "subset_accuracy",
    "hamming_score",
    "example_accuracy",
    "example_precision",
    "example_recall",
    "example_f1",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "ranking_loss",
    "average_precision",
    "label_miss_rate",
    "activation_cluster_miss_rate",
    "activation_label_miss_rate",
    "br_label_miss_rate",
    "scoring_fraction_of_flat",
    "training_fraction_of_flat",
    "partition_change_count",
    "structural_drift_count",
    "adwin_drift_count",
    "adwin_retrain_count",
    "adwin_cluster_partition_change_count",
    "adwin_replayed_samples",
    "trigger_fire_total",
    "trigger_warning_count",
    "global_trigger_disarmed_samples_final",
    "cohesion_disarmed_count_final",
    "labels_scored",
    "labels_trained",
    "final_cluster_count",
    "threshold_history_observations",
    "threshold_history_capacity",
    "threshold_partition_resets",
    "threshold_optimization_attempts",
    "threshold_successful_updates",
)

RESULT_FIELDS = (
    "model",
    "variant",
    "protocol",
    "n_test",
    "n_stream",
    "sample_limit",
    "n_features",
    "n_labels",
    "random_state",
    "global_trigger_armed_final",
) + SUMMARY_METRICS


MEMORY_SPACE = {
    "cooccurrence_decay": (0.0, 0.0001, 0.0005, 0.001, 0.002, 0.005),
    "global_min_effective_samples": (50.0, 100.0, 200.0, 400.0),
    "cohesion_min_effective_samples": (20.0, 50.0, 100.0, 200.0),
    "threshold_history_size": (200, 500, 1000, 2000),
    "threshold_min_samples": (50, 100, 200),
    "threshold_update_frequency": (50, 100, 250, 500, 1000),
}

CORE_SPACE = {
    **MEMORY_SPACE,
    "activation_learning_rate": (0.02, 0.05, 0.1),
    "activation_l2": (0.0, 0.0001, 0.001),
    "stage2_learning_rate": (0.02, 0.05, 0.1),
    "stage2_l2": (0.0, 0.0001, 0.001),
    "gate_threshold": (0.02, 0.05, 0.1, 0.2),
    "gate_margin": (0, 1, 2),
    "stage_coupling_gamma": (0.0, 0.5, 1.0),
    "max_cluster_size": (4, 8, 12, 20),
    "louvain_resolution": (0.75, 1.0, 1.5),
}

BROAD_SPACE = {
    **CORE_SPACE,
    "confidence": (0.01, 0.05, 0.1),
    "affinity_edge_threshold": (0.0, 0.01, 0.05, 0.1, 0.2),
    "forced_recluster_interval": (None, 1000, 5000, 10000),
    "activation_preprocessing": ("sparse_rms", "rms", "none"),
    "activation_scaler_decay": (0.0, 0.0001, 0.001),
    "activation_scaler_clip": (3.0, 10.0, 30.0),
    "activation_scaler_floor": (0.001, 0.01, 0.1),
    "stage2_preprocessing": ("sparse_rms", "rms", "none"),
    "stage2_scaler_decay": (0.0, 0.0001, 0.001),
    "stage2_scaler_clip": (3.0, 10.0, 30.0),
    "stage2_scaler_floor": (0.001, 0.01, 0.1),
    "migration_learning_rate_boost": (1.0, 1.5, 2.0, 3.0),
    "migration_adaptation_updates": (0, 10, 20, 50),
    "threshold_fbeta": (0.25, 0.5, 1.0),
    "threshold_recall_floor_fraction": (0.0, 0.25, 0.5, 0.75),
    "initial_label_threshold": (0.2, 0.35, 0.5, 0.65),
}

SEARCH_SPACES = {
    "memory": MEMORY_SPACE,
    "core": CORE_SPACE,
    "broad": BROAD_SPACE,
}


def memory_half_life(decay):
    """Return the exact exponential half-life in samples."""
    decay = float(decay)
    return math.inf if decay == 0.0 else 1.0 / decay


def maximum_effective_samples(decay):
    """Maximum effective sample size of the exponentially decayed mean."""
    decay = float(decay)
    if decay == 0.0:
        return math.inf
    beta = 2.0 ** (-decay)
    return (1.0 + beta) / (1.0 - beta)


def _valid_interactions(config):
    if (config["cohesion_min_effective_samples"] >
            config["global_min_effective_samples"]):
        return False
    if config["threshold_min_samples"] > config["threshold_history_size"]:
        return False
    max_effective = maximum_effective_samples(config["cooccurrence_decay"])
    if config["global_min_effective_samples"] > max_effective:
        return False
    if config["cohesion_min_effective_samples"] > max_effective:
        return False
    return True


def _config_signature(config):
    encoded = json.dumps(
        config, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def build_trial_configs(n_trials, space_name="core", search_seed=42,
                        model_seed=42):
    """Build unique configs, always including the default first."""
    n_trials = int(n_trials)
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if space_name not in SEARCH_SPACES:
        raise ValueError("Unknown search space: %s" % space_name)
    if int(search_seed) < 0 or int(model_seed) < 0:
        raise ValueError("search_seed and model_seed must be non-negative")

    base = asdict(TwoStageConfig(random_state=int(model_seed)))
    space = SEARCH_SPACES[space_name]
    rng = random.Random(int(search_seed))
    configs = [base]
    signatures = {_config_signature(base)}
    max_attempts = max(1000, n_trials * 200)

    for _ in range(max_attempts):
        if len(configs) >= n_trials:
            break
        candidate = dict(base)
        for name, values in space.items():
            candidate[name] = rng.choice(values)
        if not _valid_interactions(candidate):
            continue
        sampled = asdict(TwoStageConfig(**candidate))
        signature = _config_signature(sampled)
        if signature in signatures:
            continue
        signatures.add(signature)
        configs.append(sampled)

    if len(configs) != n_trials:
        raise RuntimeError(
            "Could only generate %d unique configs from %s space"
            % (len(configs), space_name)
        )

    width = max(4, len(str(n_trials - 1)))
    return [
        {
            "trial_index": index,
            "trial_id": "trial_%s_%s" % (
                str(index).zfill(width), _config_signature(config)
            ),
            "config": config,
        }
        for index, config in enumerate(configs)
    ]


def resolve_datasets(datasets_path, requested=None, use_all=False):
    datasets_path = os.path.abspath(datasets_path)
    if not os.path.isdir(datasets_path):
        raise FileNotFoundError("Dataset directory not found: %s" % datasets_path)
    paths = sorted(
        os.path.join(datasets_path, name)
        for name in os.listdir(datasets_path)
        if name.lower().endswith(".arff")
    )
    by_stem = {
        os.path.splitext(os.path.basename(path))[0].lower(): path
        for path in paths
    }
    by_name = {os.path.basename(path).lower(): path for path in paths}

    if use_all:
        selected = paths
    else:
        names = list(requested or DEFAULT_DATASETS)
        selected = []
        for name in names:
            key = os.path.basename(str(name).strip()).lower()
            path = by_name.get(key) or by_stem.get(
                os.path.splitext(key)[0]
            )
            if path is None:
                available = ", ".join(sorted(by_stem))
                raise FileNotFoundError(
                    "Dataset not found: %s in %s. Available datasets: %s"
                    % (name, datasets_path, available)
                )
            if path not in selected:
                selected.append(path)
    if not selected:
        raise ValueError("No ARFF datasets selected")

    result = []
    for path in selected:
        schema = inspect_arff_schema(path)
        result.append({
            "dataset": os.path.splitext(os.path.basename(path))[0],
            "path": os.path.abspath(path),
            "bytes": int(os.path.getsize(path)),
            "mtime_ns": int(os.stat(path).st_mtime_ns),
            "n_features": int(schema.n_features),
            "n_labels": int(schema.n_labels),
        })
    return result


def create_manifest(args):
    datasets = resolve_datasets(
        args.datasets_path, requested=args.dataset, use_all=args.all_datasets
    )
    trials = build_trial_configs(
        args.trials,
        space_name=args.space,
        search_seed=args.seed,
        model_seed=args.model_seed,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "architecture_version": TwoStageMLDynED.ARCHITECTURE_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "search_space": args.space,
        "search_seed": int(args.seed),
        "model_seed": int(args.model_seed),
        "objective": args.objective,
        "objective_direction": OBJECTIVE_DIRECTIONS[args.objective],
        "max_samples": args.max_samples,
        "datasets": datasets,
        "trials": trials,
    }


def _atomic_write_json(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _atomic_write_csv(frame, path):
    temporary = path + ".tmp"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def prepare_sweep(args):
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.abspath(os.path.join("sweeps", "sweep_" + timestamp))
    else:
        output_dir = os.path.abspath(args.output_dir)
    manifest_path = os.path.join(output_dir, "manifest.json")

    if os.path.isfile(manifest_path):
        if not args.resume:
            raise FileExistsError(
                "Sweep already exists; pass --resume or choose another output dir: "
                + output_dir
            )
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported sweep manifest version")
        return output_dir, manifest

    if args.resume:
        raise FileNotFoundError("No sweep manifest to resume: %s" % output_dir)
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        raise FileExistsError("Output directory is not empty: %s" % output_dir)
    os.makedirs(output_dir, exist_ok=True)
    manifest = create_manifest(args)
    _atomic_write_json(manifest, manifest_path)
    return output_dir, manifest


def _result_record(job):
    started = time.perf_counter()
    record = {
        "trial_index": int(job["trial_index"]),
        "trial_id": job["trial_id"],
        "dataset": job["dataset"],
        "status": "error",
        "duration_seconds": 0.0,
        "error": "",
    }
    try:
        output = io.StringIO()
        # Per-trial starvation warnings remain available in the exported
        # diagnostics; keep repeated worker warnings from flooding the sweep
        # console.
        with redirect_stdout(output), redirect_stderr(output):
            result = run_experiment_realdata(
                job["path"],
                job["dataset"],
                show_progress=False,
                config=job["config"],
                max_samples=job["max_samples"],
            )
        record["status"] = "ok"
        for name in RESULT_FIELDS:
            if name in result:
                record[name] = result[name]
    except Exception as exc:
        record["error"] = "%s: %s" % (type(exc).__name__, exc)
    record["duration_seconds"] = time.perf_counter() - started
    return record


def _record_key(record):
    return str(record["trial_id"]), str(record["dataset"])


def load_result_records(path):
    if not os.path.isfile(path):
        return {}
    frame = pd.read_csv(path)
    return {
        _record_key(record): record
        for record in frame.to_dict(orient="records")
    }


def save_result_records(records, path):
    rows = list(records.values())
    rows.sort(key=lambda row: (int(row["trial_index"]), str(row["dataset"])))
    _atomic_write_csv(pd.DataFrame(rows), path)


def summarize_results(manifest, records):
    dataset_count = len(manifest["datasets"])
    result_rows = list(records.values())
    summary_rows = []
    for trial in manifest["trials"]:
        matching = [
            row for row in result_rows
            if str(row.get("trial_id")) == trial["trial_id"]
        ]
        successful = [row for row in matching if row.get("status") == "ok"]
        row = {
            "trial_index": trial["trial_index"],
            "trial_id": trial["trial_id"],
            "datasets_expected": dataset_count,
            "datasets_succeeded": len(successful),
            "datasets_failed": sum(
                item.get("status") == "error" for item in matching
            ),
            "complete": len(successful) == dataset_count,
            "total_duration_seconds": sum(
                float(item.get("duration_seconds", 0.0)) for item in matching
            ),
            "memory_half_life_samples": memory_half_life(
                trial["config"]["cooccurrence_decay"]
            ),
        }
        for metric in SUMMARY_METRICS:
            values = pd.to_numeric(
                pd.Series([item.get(metric) for item in successful]),
                errors="coerce",
            ).dropna()
            row["mean_" + metric] = (
                float(values.mean()) if len(values) else math.nan
            )
            row["std_" + metric] = (
                float(values.std(ddof=0)) if len(values) else math.nan
            )
        for name, value in trial["config"].items():
            row["config_" + name] = value
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    objective_column = "mean_" + manifest["objective"]
    eligible = summary["complete"] & summary[objective_column].notna()
    summary["rank"] = math.nan
    summary.loc[eligible, "rank"] = summary.loc[eligible, objective_column].rank(
        method="min",
        ascending=manifest["objective_direction"] == "min",
    )
    summary = summary.sort_values(
        ["complete", "rank", "trial_index"],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    return summary


def accuracy_compute_pareto(summary):
    required = ("mean_micro_f1", "mean_scoring_fraction_of_flat")
    if any(name not in summary.columns for name in required):
        return summary.iloc[0:0].copy()
    candidates = summary[
        summary["complete"]
        & summary[required[0]].notna()
        & summary[required[1]].notna()
    ].copy()
    keep = []
    for index, candidate in candidates.iterrows():
        dominated = False
        for other_index, other in candidates.iterrows():
            if index == other_index:
                continue
            no_worse = (
                other[required[0]] >= candidate[required[0]]
                and other[required[1]] <= candidate[required[1]]
            )
            strictly_better = (
                other[required[0]] > candidate[required[0]]
                or other[required[1]] < candidate[required[1]]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            keep.append(index)
    return candidates.loc[keep].sort_values(
        [required[0], required[1]], ascending=[False, True]
    )


def write_summaries(output_dir, manifest, records):
    summary = summarize_results(manifest, records)
    _atomic_write_csv(summary, os.path.join(output_dir, "summary.csv"))
    pareto = accuracy_compute_pareto(summary)
    _atomic_write_csv(pareto, os.path.join(output_dir, "pareto.csv"))

    ranked = summary[summary["rank"].notna()]
    if not ranked.empty:
        best = ranked.sort_values("rank").iloc[0]
        trial = next(
            item for item in manifest["trials"]
            if item["trial_id"] == best["trial_id"]
        )
        payload = {
            "trial_id": trial["trial_id"],
            "objective": manifest["objective"],
            "objective_direction": manifest["objective_direction"],
            "objective_value": float(
                best["mean_" + manifest["objective"]]
            ),
            "config": trial["config"],
        }
        _atomic_write_json(payload, os.path.join(output_dir, "best_config.json"))
    return summary, pareto


def build_jobs(manifest, existing, retry_errors=False):
    jobs = []
    for trial in manifest["trials"]:
        for dataset in manifest["datasets"]:
            key = (trial["trial_id"], dataset["dataset"])
            previous = existing.get(key)
            if previous is not None:
                if previous.get("status") == "ok":
                    continue
                if not retry_errors:
                    continue
            jobs.append({
                "trial_index": trial["trial_index"],
                "trial_id": trial["trial_id"],
                "config": trial["config"],
                "dataset": dataset["dataset"],
                "path": dataset["path"],
                "max_samples": manifest["max_samples"],
            })
    return jobs


def run_sweep(output_dir, manifest, workers=1, retry_errors=False):
    results_path = os.path.join(output_dir, "results.csv")
    records = load_result_records(results_path)
    jobs = build_jobs(manifest, records, retry_errors=retry_errors)
    total_planned = len(manifest["trials"]) * len(manifest["datasets"])
    print(
        "Sweep: %d configs x %d datasets = %d evaluations"
        % (len(manifest["trials"]), len(manifest["datasets"]), total_planned)
    )
    print("Pending evaluations: %d" % len(jobs))
    print("Output: %s" % output_dir)
    if not jobs:
        return write_summaries(output_dir, manifest, records)

    completed = 0

    def accept(record):
        nonlocal completed
        records[_record_key(record)] = record
        save_result_records(records, results_path)
        write_summaries(output_dir, manifest, records)
        completed += 1
        metric = manifest["objective"]
        value = record.get(metric)
        value_text = "" if value is None else " %s=%.5g" % (metric, value)
        print(
            "[%d/%d] %s / %s: %s%s (%.2fs)"
            % (
                completed,
                len(jobs),
                record["trial_id"],
                record["dataset"],
                record["status"],
                value_text,
                record["duration_seconds"],
            )
        )

    if workers <= 1:
        for job in jobs:
            accept(_result_record(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_result_record, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = {
                        "trial_index": job["trial_index"],
                        "trial_id": job["trial_id"],
                        "dataset": job["dataset"],
                        "status": "error",
                        "duration_seconds": 0.0,
                        "error": "%s: %s" % (type(exc).__name__, exc),
                    }
                accept(record)
    return write_summaries(output_dir, manifest, records)


def _positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative_integer(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible, resumable random TwoStageMLDynED "
            "hyperparameter sweeps."
        )
    )
    parser.add_argument("--datasets-path", default=DEFAULT_DATASETS_PATH)
    parser.add_argument(
        "--dataset", action="append", default=None,
        help=(
            "Dataset filename or stem; repeat as needed. Defaults to "
            "Emotions, Yeast, Enron, and Scene."
        ),
    )
    parser.add_argument(
        "--all-datasets", action="store_true",
        help="Use every ARFF dataset; potentially very expensive.",
    )
    parser.add_argument(
        "--space", choices=tuple(SEARCH_SPACES), default="core",
        help="memory tunes horizons/windows; core adds learning/gating; broad adds preprocessing and migration.",
    )
    parser.add_argument("--trials", type=_positive_integer, default=20)
    parser.add_argument("--seed", type=_nonnegative_integer, default=42)
    parser.add_argument("--model-seed", type=_nonnegative_integer, default=42)
    parser.add_argument(
        "--objective", choices=tuple(OBJECTIVE_DIRECTIONS), default="micro_f1"
    )
    parser.add_argument("--workers", type=_positive_integer, default=1)
    parser.add_argument(
        "--max-samples", type=_positive_integer, default=None,
        help="Optional per-dataset stream limit for exploratory sweeps.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Write the manifest without evaluating configurations.",
    )
    return parser.parse_args(argv)


def _print_summary(summary, pareto, manifest):
    ranked = summary[summary["rank"].notna()].head(5)
    if ranked.empty:
        print("No complete successful trials to rank.")
        return
    columns = [
        "rank",
        "trial_id",
        "mean_" + manifest["objective"],
        "mean_micro_f1",
        "mean_ranking_loss",
        "mean_scoring_fraction_of_flat",
        "memory_half_life_samples",
        "config_threshold_history_size",
    ]
    columns = list(dict.fromkeys(
        name for name in columns if name in ranked.columns
    ))
    print("\nTop configurations:")
    print(ranked[columns].to_string(index=False))
    print("\nAccuracy/compute Pareto configurations: %d" % len(pareto))


def main(argv=None):
    args = parse_args(argv)
    output_dir, manifest = prepare_sweep(args)
    print("Search space: %s" % manifest["search_space"])
    print(
        "Datasets: %s"
        % ", ".join(item["dataset"] for item in manifest["datasets"])
    )
    print(
        "Memory half-life values: %s"
        % ", ".join(
            "infinite" if decay == 0.0 else "%g" % memory_half_life(decay)
            for decay in SEARCH_SPACES[manifest["search_space"]][
                "cooccurrence_decay"
            ]
        )
    )
    if args.dry_run:
        print("Dry run complete. Manifest: %s" % os.path.join(
            output_dir, "manifest.json"
        ))
        return 0
    summary, pareto = run_sweep(
        output_dir,
        manifest,
        workers=args.workers,
        retry_errors=args.retry_errors,
    )
    _print_summary(summary, pareto, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
