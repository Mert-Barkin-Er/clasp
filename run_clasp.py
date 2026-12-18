"""Prequential evaluation runner for Lean CLASP v2 on ARFF and sparse text streams."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime
import io
from itertools import chain, islice
import os
from time import perf_counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from clasp import CLASP, CLASPConfig, flat_br_config
from clasp_arff_stream import inspect_arff_schema, iter_arff_rows
from clasp_evaluation import PrequentialMultilabelMetrics
from clasp_experiment_diagnostics import compact_model_diagnostics


PARALLEL_DATASET_WORKERS = max(
    1,
    min(int(os.getenv("CLASP_DATASET_WORKERS", "1")), os.cpu_count() or 1),
)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_PATH = os.path.join(PROJECT_DIR, "datasets", "real")


def format_duration(seconds: float) -> str:
    """Format a non-negative duration as HH:MM:SS.ss."""
    centiseconds = int(max(0.0, float(seconds)) * 100.0 + 0.5)
    hours, remainder = divmod(centiseconds, 60 * 60 * 100)
    minutes, remainder = divmod(remainder, 60 * 100)
    whole_seconds, fraction = divmod(remainder, 100)
    return "%02d:%02d:%02d.%02d" % (hours, minutes, whole_seconds, fraction)


def safe_divide(numer: Any, denom: Any) -> np.ndarray:
    numer_a = np.asarray(numer, dtype=float)
    denom_a = np.asarray(denom, dtype=float)
    return np.divide(
        numer_a,
        denom_a,
        out=np.zeros_like(numer_a, dtype=float),
        where=denom_a != 0,
    )


def _positive_integer_or_none(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    numeric = float(value)
    if not np.isfinite(numeric) or not numeric.is_integer() or numeric < 1:
        raise ValueError("%s must be a positive integer or None" % name)
    return int(numeric)


def experiment_variant(config: CLASPConfig) -> str:
    if config.partition_mode == "flat":
        part = "flat-global-fm" if config.use_mech_a2 else "flat-br"
    elif config.random_label_clusters:
        part = "random-clusters"
    elif config.partition_mode == "frozen":
        part = "frozen-clusters"
    else:
        part = "adaptive-clusters"
    a1 = "a1-on" if (config.use_mech_a1 and config.partition_mode != "flat") else "a1-off"
    a2 = "a2-on" if config.use_mech_a2 else "a2-off"
    return (
        "clasp-v2_%s_%s_%s_opt-%s_cal-%s_drift-%s_buck-%s_dq-%s_seed%d"
        % (
            part,
            a1,
            a2,
            config.opt_mode,
            config.cal_mode,
            config.drift_mode,
            config.bucketing_mode,
            config.diag_quad_mode,
            config.random_state,
        )
    )


def run_experiment_realdata(
    arff_path: str,
    dataset_name: str,
    show_progress: bool = True,
    config: Optional[CLASPConfig | Dict[str, Any]] = None,
    injected_drift_sample: Optional[int] = None,
    max_samples: Optional[int] = None,
    model_observer: Optional[Callable[[CLASP], None]] = None,
    metric_interval: Optional[int] = None,
    metric_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run full-stream test-then-train evaluation on an ARFF stream."""
    schema = inspect_arff_schema(arff_path)
    return run_experiment_stream(
        iter_arff_rows(arff_path, schema),
        dataset_name,
        n_features=schema.n_features,
        n_labels=schema.n_labels,
        show_progress=show_progress,
        config=config,
        injected_drift_sample=injected_drift_sample,
        max_samples=max_samples,
        model_observer=model_observer,
        metric_interval=metric_interval,
        metric_observer=metric_observer,
    )


def run_experiment_sparse_text(
    paths: List[str],
    dataset_name: str,
    show_progress: bool = True,
    config: Optional[CLASPConfig | Dict[str, Any]] = None,
    injected_drift_sample: Optional[int] = None,
    max_samples: Optional[int] = None,
    model_observer: Optional[Callable[[CLASP], None]] = None,
    metric_interval: Optional[int] = None,
    metric_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run full-stream prequential evaluation on one or more sparse text XMLC files."""
    from dyned_sparse_text_stream import (
        inspect_sparse_text_schema,
        iter_sparse_text_rows,
    )

    schemas = [inspect_sparse_text_schema(p) for p in paths]
    n_features = schemas[0].n_features
    n_labels = schemas[0].n_labels
    for sc in schemas[1:]:
        if sc.n_features != n_features or sc.n_labels != n_labels:
            raise ValueError("All sparse text files must share n_features and n_labels")
    rows = chain.from_iterable(
        iter_sparse_text_rows(p, sc) for p, sc in zip(paths, schemas)
    )
    return run_experiment_stream(
        rows,
        dataset_name,
        n_features=n_features,
        n_labels=n_labels,
        show_progress=show_progress,
        config=config,
        injected_drift_sample=injected_drift_sample,
        max_samples=max_samples,
        model_observer=model_observer,
        metric_interval=metric_interval,
        metric_observer=metric_observer,
    )


def run_experiment_stream(
    rows: Iterable[Tuple[np.ndarray, np.ndarray]],
    dataset_name: str,
    *,
    n_features: int,
    n_labels: int,
    show_progress: bool = True,
    config: Optional[CLASPConfig | Dict[str, Any]] = None,
    injected_drift_sample: Optional[int] = None,
    max_samples: Optional[int] = None,
    model_observer: Optional[Callable[[CLASP], None]] = None,
    metric_interval: Optional[int] = None,
    metric_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Evaluate numeric (features, labels) rows with strict test-then-train order."""
    if isinstance(metric_interval, (bool, np.bool_)):
        raise ValueError("metric_interval must be a positive integer or None")
    metric_interval = _positive_integer_or_none(metric_interval, "metric_interval")
    if metric_observer is not None:
        if metric_interval is None:
            raise ValueError("metric_observer requires metric_interval")
        if not callable(metric_observer):
            raise TypeError("metric_observer must be callable")

    started_at = perf_counter()
    print("\n%s" % ("=" * 60))
    print("Dataset: %s" % dataset_name)
    print("%s" % ("=" * 60))

    injected_drift_sample = _positive_integer_or_none(
        injected_drift_sample, "injected_drift_sample"
    )
    max_samples = _positive_integer_or_none(max_samples, "max_samples")

    if config is None:
        cfg = CLASPConfig()
    elif isinstance(config, dict):
        cfg = CLASPConfig(**config)
    elif isinstance(config, CLASPConfig):
        cfg = config
    else:
        raise TypeError("config must be CLASPConfig, a dict, or None")

    model = CLASP(n_labels=n_labels, config=cfg)
    if injected_drift_sample is not None:
        model.watch_trigger_fires_from(injected_drift_sample)
    if model_observer is not None:
        model_observer(model)
    variant = experiment_variant(model.config)

    print("   Architecture: %s (%s)" % (type(model).__name__, model.ARCHITECTURE_VERSION))
    print("   Protocol: full-stream test-then-train")
    print("   Features: %d, Labels: %d" % (n_features, n_labels))

    metric_tracker = PrequentialMultilabelMetrics(n_labels)
    window_tracker = (
        PrequentialMultilabelMetrics(n_labels)
        if metric_observer is not None
        else None
    )
    window_start = 1
    n_processed = 0

    def emit_metric_checkpoint() -> None:
        assert window_tracker is not None and metric_observer is not None
        cumulative_metrics = metric_tracker.compute()
        window_metrics = window_tracker.compute()
        elapsed_seconds = perf_counter() - started_at
        for scope, first_sample, values in (
            ("cumulative", 1, cumulative_metrics),
            ("window", window_start, window_metrics),
        ):
            metric_observer(
                {
                    **values,
                    "n_samples": n_processed,
                    "elapsed_seconds": elapsed_seconds,
                    "metric_scope": scope,
                    "window_start": first_sample,
                    "window_end": n_processed,
                    "n_window_samples": values["n_samples"],
                }
            )

    if max_samples is not None:
        rows = islice(rows, max_samples)
    rows_iter = tqdm(
        rows,
        desc="   Test-then-train",
        disable=not show_progress,
    )
    for x, y_true in rows_iter:
        trace = model.predict_detailed(x)
        y_pred = trace.prediction
        scores = trace.combined_scores
        metric_tracker.update(y_true, y_pred, scores)
        if window_tracker is not None:
            window_tracker.update(y_true, y_pred, scores)
        model.learn_one(x, y_true, prediction_trace=trace)
        if model_observer is not None:
            model_observer(model)
        n_processed += 1
        if window_tracker is not None and n_processed % metric_interval == 0:
            emit_metric_checkpoint()
            window_tracker = PrequentialMultilabelMetrics(n_labels)
            window_start = n_processed + 1

    if window_tracker is not None and window_start <= n_processed:
        emit_metric_checkpoint()

    metrics = metric_tracker.compute()
    n_total = metrics.pop("n_samples")
    diagnostics = model.diagnostics()
    error = diagnostics["error_decomposition"]
    compute = diagnostics["compute"]
    thresholds = diagnostics["thresholds"]
    v2 = diagnostics["v2"]

    live_score_frac = float(
        safe_divide(
            compute["live_activators_scored"] + compute["live_labels_scored"],
            compute["live_flat_scoring_equivalent"],
        ).item()
    )
    total_score_frac = float(
        safe_divide(
            compute["activators_scored"] + compute["labels_scored"],
            compute["flat_scoring_equivalent"],
        ).item()
    )

    print("   Processed samples: %d" % n_total)
    print(
        "   Subset Acc: %.2f%%, H.Loss: %.4f, Ex-F1: %.4f, "
        "Micro-F1: %.4f, Macro-F1: %.4f, GateRecC: %.3f, "
        "LiveScoreFrac: %.3f, DriftResets: %d (loc=%d, glob=%d)"
        % (
            metrics["subset_accuracy"] * 100.0,
            metrics["hamming_loss"],
            metrics["example_f1"],
            metrics["micro_f1"],
            metrics["macro_f1"],
            error["gate_recall_cluster"],
            live_score_frac,
            model.adwin_drift_count,
            diagnostics["adwin"]["local_resets"],
            diagnostics["adwin"]["global_resets"],
        )
    )

    result: Dict[str, Any] = {
        "dataset": dataset_name,
        "model": type(model).__name__,
        "architecture": "clasp_v2",
        "architecture_version": model.ARCHITECTURE_VERSION,
        "variant": variant,
        "protocol": "full_stream_test_then_train",
        "n_train": 0,
        "n_test": n_total,
        "n_stream": n_total,
        "sample_limit": max_samples,
        "n_features": n_features,
        "n_labels": n_labels,
        "random_state": model.config.random_state,
    }
    result.update(metrics)
    result.update(
        {
            "label_miss_rate": error["label_miss_rate"],
            "activation_cluster_miss_rate": error[
                "activation_cluster_miss_rate"
            ],
            "activation_label_miss_rate": error["activation_label_miss_rate"],
            "br_label_miss_rate": error["br_label_miss_rate"],
            "activation_missed_clusters": error["activation_missed_clusters"],
            "activation_missed_labels": error["activation_missed_labels"],
            "br_missed_labels": error["br_missed_labels"],
            "false_negative_labels": error["missed_labels"],
            "false_positive_activated_clusters": error[
                "false_positive_activated_clusters"
            ],
            "live_activators_scored": compute["live_activators_scored"],
            "live_labels_scored": compute["live_labels_scored"],
            "activators_scored": compute["activators_scored"],
            "activators_trained": compute["activators_trained"],
            "labels_scored": compute["labels_scored"],
            "labels_trained": compute["labels_trained"],
            "live_scoring_fraction_of_flat": live_score_frac,
            "scoring_fraction_of_flat": float(
                safe_divide(
                    compute["labels_scored"], compute["flat_scoring_equivalent"]
                ).item()
            ),
            "training_fraction_of_flat": float(
                safe_divide(
                    compute["labels_trained"],
                    compute["flat_training_equivalent"],
                ).item()
            ),
            "total_scoring_fraction_of_flat": total_score_frac,
            "total_training_fraction_of_flat": float(
                safe_divide(
                    compute["activators_trained"] + compute["labels_trained"],
                    compute["flat_training_equivalent"],
                ).item()
            ),
            "partition_mode": model.config.partition_mode,
            "random_label_clusters": model.config.random_label_clusters,
            "opt_mode": model.config.opt_mode,
            "cal_mode": model.config.cal_mode,
            "drift_mode": model.config.drift_mode,
            "bucketing_mode": model.config.bucketing_mode,
            "bucket_max": model.config.bucket_max,
            "burn_in": model.config.burn_in,
            "use_mech_a1": bool(v2["use_mech_a1"]),
            "use_mech_a2": bool(v2["use_mech_a2"]),
            "diag_quad_mode": model.config.diag_quad_mode,
            "loss_mode": model.config.loss_mode,
            "threshold_history_observations": thresholds["history_size"],
            "threshold_history_capacity": thresholds["history_capacity"],
            "threshold_partition_resets": thresholds["partition_resets"],
            "threshold_optimization_attempts": thresholds[
                "optimization_attempts"
            ],
            "threshold_successful_updates": thresholds["successful_updates"],
            "mean_threshold_final": thresholds["mean_threshold"],
            "adwin_delta": model.config.delta_drift,
            "adwin_clock": model.config.adwin_clock,
            "adwin_retrain_window_size": model.config.R_cap,
        }
    )
    result.update(
        compact_model_diagnostics(
            model, injected_drift_sample=injected_drift_sample
        )
    )
    result["duration_seconds"] = perf_counter() - started_at
    print("   Elapsed time: %s" % format_duration(result["duration_seconds"]))
    return result


def run_experiment_worker(
    arff_path: str,
    dataset_name: str,
    config: Optional[CLASPConfig] = None,
    injected_drift_sample: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Tuple[Dict[str, Any], str]:
    log = io.StringIO()
    with redirect_stdout(log):
        result = run_experiment_realdata(
            arff_path,
            dataset_name,
            show_progress=False,
            config=config,
            injected_drift_sample=injected_drift_sample,
            max_samples=max_samples,
        )
    return result, log.getvalue()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prequential evaluation of Lean CLASP v2 on ARFF or sparse text streams."
    )
    parser.add_argument(
        "--datasets-path",
        default=DEFAULT_DATASETS_PATH,
        help="Directory containing .arff files (default: datasets/real).",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset filename or stem to run; repeat for multiple datasets.",
    )
    parser.add_argument(
        "--sparse-text-file",
        action="append",
        default=None,
        help="Optional sparse text XMLC file(s) to evaluate sequentially as one stream.",
    )
    parser.add_argument(
        "--sparse-dataset-name",
        default="sparse_stream",
        help="Dataset name recorded when using --sparse-text-file.",
    )

    # --- Partition & control modes ---
    parser.add_argument(
        "--partition-mode",
        choices=("adaptive", "frozen", "flat"),
        default="adaptive",
        help="Partition policy: adaptive (default), frozen after warmup, or flat BR.",
    )
    parser.add_argument(
        "--flat-br",
        action="store_true",
        help="Shortcut for confounder-free matched BR_AdaNorm (flat, A1 off, A2 off).",
    )
    parser.add_argument(
        "--random-label-clusters",
        action="store_true",
        help="Randomize label membership while matching learned cluster sizes.",
    )

    # --- Effectiveness pillars & optimizer ---
    parser.add_argument(
        "--opt-mode",
        choices=("adagrad_norm", "adagrad", "sgd"),
        default="adagrad_norm",
        help="Online optimizer (default: adagrad_norm, O(L) extra memory).",
    )
    parser.add_argument(
        "--loss-mode",
        choices=("bce", "cb_bce", "asl_lite"),
        default="bce",
        help="Stage-1 loss (default: bce).",
    )
    parser.add_argument(
        "--disable-mech-a1",
        action="store_true",
        help="Disable Pillar 1 (Mech A1 community activator-logit sharing).",
    )
    parser.add_argument(
        "--disable-mech-a2",
        action="store_true",
        help="Disable Pillar 2 (Mech A2 self-gated Cluster_QuadFM).",
    )
    parser.add_argument(
        "--disable-fm-gate",
        action="store_true",
        help="Disable online relative log-loss gate beta_fm (force beta_fm=1).",
    )
    parser.add_argument(
        "--fm-rank",
        type=int,
        default=None,
        help="Override Cluster_QuadFM rank R (default: 8 if diag_quad else 4).",
    )
    parser.add_argument(
        "--diag-quad-mode",
        choices=("auto", "on", "off"),
        default="auto",
        help="Continuous diagonal quadratic augmentation mode (default: auto).",
    )

    # --- Bucketing, gating, calibration & drift ---
    parser.add_argument(
        "--bucketing-mode",
        choices=("aligned", "freq_v1", "none"),
        default="aligned",
        help="Rare-label bucketing mode (default: aligned).",
    )
    parser.add_argument(
        "--bucket-max",
        type=int,
        default=16,
        help="Maximum rare-label bucket size (< 2 disables bucketing).",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=50,
        help="Activator burn-in updates during which a cluster is always admitted.",
    )
    parser.add_argument(
        "--disable-cost-gate",
        action="store_true",
        help="Disable live-measured small-L / ScoreRatio hysteresis gating guard.",
    )
    parser.add_argument(
        "--disable-dormant",
        action="store_true",
        help="Disable zero-cost dormant unseen-label pool.",
    )
    parser.add_argument(
        "--disable-transfer",
        action="store_true",
        help="Disable debiased Jaccard softmax-OR activator transfer.",
    )
    parser.add_argument(
        "--disable-top-r",
        action="store_true",
        help="Disable top-r_t union admission in the gate.",
    )
    parser.add_argument(
        "--disable-tau-g",
        action="store_true",
        help="Disable tau_g threshold admission in the gate.",
    )
    parser.add_argument(
        "--disable-eb-rt",
        action="store_true",
        help="Use legacy Hoeffding mean r_t instead of EB-CDF quantile r_t.",
    )
    parser.add_argument(
        "--coupled-scores",
        action="store_true",
        help="Multiply label probabilities by activator score (ablation).",
    )
    parser.add_argument(
        "--admitted-only-stage1",
        action="store_true",
        help="Train label models only when gate-admitted (ablation).",
    )
    parser.add_argument(
        "--cal-mode",
        choices=("v2_flat", "v2_hier", "none"),
        default="v2_flat",
        help="Threshold calibration mode (default: v2_flat).",
    )
    parser.add_argument(
        "--drift-mode",
        choices=("local_f1", "global_f1", "none"),
        default="local_f1",
        help="Concept drift recovery mode (default: local_f1).",
    )
    parser.add_argument(
        "--cooccurrence-decay",
        type=float,
        default=1.0 / 1000.0,
        help="Lazy exponential forgetting rate for sparse co-occurrence (default: 0.001).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--injected-drift-sample",
        type=int,
        default=None,
        help="Optional known drift sample index for time-to-fire reporting.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional positive per-dataset stream limit for quick runs.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV path (default: results_clasp_v2_<timestamp>.csv).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=PARALLEL_DATASET_WORKERS,
        help="Dataset workers; defaults to 1 for bounded memory.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> CLASPConfig:
    if args.flat_br:
        return flat_br_config(
            opt_mode=args.opt_mode,
            loss_mode=args.loss_mode,
            diag_quad_mode=args.diag_quad_mode,
            cal_mode=args.cal_mode,
            drift_mode=args.drift_mode,
            use_dormant=not args.disable_dormant,
            random_state=args.seed,
        )
    return CLASPConfig(
        partition_mode=args.partition_mode,
        random_label_clusters=args.random_label_clusters,
        use_mech_a1=not args.disable_mech_a1,
        use_mech_a2=not args.disable_mech_a2,
        use_fm_gate=not args.disable_fm_gate,
        fm_rank=args.fm_rank,
        diag_quad_mode=args.diag_quad_mode,
        use_dormant=not args.disable_dormant,
        bucketing_mode=args.bucketing_mode,
        bucket_max=args.bucket_max,
        burn_in=args.burn_in,
        use_cost_gate=not args.disable_cost_gate,
        opt_mode=args.opt_mode,
        loss_mode=args.loss_mode,
        lambda_co=args.cooccurrence_decay,
        use_eb_rt=not args.disable_eb_rt,
        use_top_r=not args.disable_top_r,
        use_tau_g=not args.disable_tau_g,
        coupled_scores=args.coupled_scores,
        admitted_only_stage1=args.admitted_only_stage1,
        use_transfer=not args.disable_transfer,
        cal_mode=args.cal_mode,
        drift_mode=args.drift_mode,
        random_state=args.seed,
    )


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)

    print("=" * 60)
    print("Lean CLASP v2 — Prequential Evaluation")
    print("=" * 60)
    print("Source: %s" % PROJECT_DIR)
    print("Variant: %s" % experiment_variant(config))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = args.output or f"results_clasp_v2_{timestamp}.csv"

    results: List[Dict[str, Any]] = []

    if args.sparse_text_file:
        res = run_experiment_sparse_text(
            args.sparse_text_file,
            args.sparse_dataset_name,
            config=config,
            injected_drift_sample=args.injected_drift_sample,
            max_samples=args.max_samples,
        )
        results.append(res)
        pd.DataFrame(results).to_csv(output_file, index=False)
        print(f"   [Saved to {output_file}]")
    else:
        datasets_path = args.datasets_path
        if not os.path.isdir(datasets_path):
            raise FileNotFoundError(
                "Dataset directory not found: %s" % datasets_path
            )
        arff_files = sorted(
            f for f in os.listdir(datasets_path) if f.endswith(".arff")
        )
        if args.dataset:
            requested = {
                value.lower()
                if value.lower().endswith(".arff")
                else (value + ".arff").lower()
                for value in args.dataset
            }
            arff_files = [
                name for name in arff_files if name.lower() in requested
            ]

        print(f"\nFound {len(arff_files)} datasets:")
        for f in arff_files:
            print(f"   - {f}")
        if not arff_files:
            raise ValueError("No matching ARFF datasets found.")

        dataset_order = {
            f.replace(".arff", ""): i for i, f in enumerate(arff_files)
        }

        def save_results() -> None:
            ordered = sorted(
                results,
                key=lambda r: dataset_order.get(
                    r["dataset"], len(dataset_order)
                ),
            )
            pd.DataFrame(ordered).to_csv(output_file, index=False)
            print(f"   [Saved to {output_file}]")

        if args.workers <= 1 or len(arff_files) <= 1:
            for arff_file in arff_files:
                arff_path = os.path.join(datasets_path, arff_file)
                dataset_name = arff_file.replace(".arff", "")
                results.append(
                    run_experiment_realdata(
                        arff_path,
                        dataset_name,
                        config=config,
                        injected_drift_sample=args.injected_drift_sample,
                        max_samples=args.max_samples,
                    )
                )
                save_results()
        else:
            worker_count = min(args.workers, len(arff_files))
            print(f"\nRunning up to {worker_count} datasets in parallel")
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(
                        run_experiment_worker,
                        os.path.join(datasets_path, arff_file),
                        arff_file.replace(".arff", ""),
                        config,
                        args.injected_drift_sample,
                        args.max_samples,
                    ): arff_file
                    for arff_file in arff_files
                }
                for future in as_completed(futures):
                    arff_file = futures[future]
                    result, log = future.result()
                    if log.strip():
                        print(log.rstrip())
                    results.append(result)
                    print(f"   Finished {arff_file}")
                    save_results()

    results_df = pd.DataFrame(results)
    print(f"\n{'=' * 60}")
    print(f"Results saved to: {output_file}")
    print(f"{'=' * 60}")

    print("\n" + "=" * 140)
    print("SUMMARY OF RESULTS")
    print("=" * 140)
    print(
        f"{'Dataset':<18} {'S.Acc':>7} {'H.Loss':>7} {'Ex.F1':>7} "
        f"{'Mi.F1':>7} {'Ma.F1':>7} {'GateC':>7} {'Score':>7} "
        f"{'BetaFM':>7} {'Drift':>6} {'MaxMs':>7} {'Elapsed':>11}"
    )
    print("-" * 140)
    for _, row in results_df.iterrows():
        print(
            f"{row['dataset']:<18} {row['subset_accuracy']:>7.4f} "
            f"{row['hamming_loss']:>7.4f} {row['example_f1']:>7.4f} "
            f"{row['micro_f1']:>7.4f} {row['macro_f1']:>7.4f} "
            f"{row['gate_recall_cluster']:>7.4f} "
            f"{row['live_scoring_fraction_of_flat']:>7.4f} "
            f"{row['mean_beta_fm']:>7.3f} {int(row['adwin_drift_count']):>6d} "
            f"{row['max_step_ms']:>7.2f} "
            f"{format_duration(row['duration_seconds']):>11}"
        )
    print("-" * 140)
    print(
        f"{'AVERAGE':<18} {results_df['subset_accuracy'].mean():>7.4f} "
        f"{results_df['hamming_loss'].mean():>7.4f} "
        f"{results_df['example_f1'].mean():>7.4f} "
        f"{results_df['micro_f1'].mean():>7.4f} "
        f"{results_df['macro_f1'].mean():>7.4f} "
        f"{results_df['gate_recall_cluster'].mean():>7.4f} "
        f"{results_df['live_scoring_fraction_of_flat'].mean():>7.4f} "
        f"{results_df['mean_beta_fm'].mean():>7.3f} "
        f"{results_df['adwin_drift_count'].mean():>6.1f} "
        f"{results_df['max_step_ms'].mean():>7.2f} "
        f"{format_duration(results_df['duration_seconds'].mean()):>11}"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
