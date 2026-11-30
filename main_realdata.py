import io
from itertools import islice
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dyned_adwin import (
    ADWIN_IMPLEMENTATION_VERSION,
    ADWIN_SOURCE_PATH,
)
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_selective import SELECTIVE_DEFAULTS, SelectiveCLASP, selective_config
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
import os
from datetime import datetime
from time import perf_counter
from tqdm import tqdm


PARALLEL_DATASET_WORKERS = max(1, min(
    int(os.getenv("MLDYNED_DATASET_WORKERS", "1")),
    os.cpu_count() or 1,
))
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_PATH = os.path.join(PROJECT_DIR, "datasets")
# "selective" is SelectiveCLASP (dyned_selective); "two_stage" is the original
# TwoStageMLDynED. The command line defaults to "selective"; library callers of
# run_experiment_realdata keep "two_stage" unless they pass architecture.
ARCHITECTURES = ("selective", "two_stage")


def format_duration(seconds):
    """Format a non-negative duration as HH:MM:SS.ss."""
    centiseconds = int(max(0.0, float(seconds)) * 100.0 + 0.5)
    hours, remainder = divmod(centiseconds, 60 * 60 * 100)
    minutes, remainder = divmod(remainder, 60 * 100)
    whole_seconds, fraction = divmod(remainder, 100)
    return "%02d:%02d:%02d.%02d" % (
        hours, minutes, whole_seconds, fraction
    )


def safe_divide(numer, denom):
    numer = np.asarray(numer, dtype=float)
    denom = np.asarray(denom, dtype=float)
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom != 0)


def _positive_integer_or_none(value, name):
    if value is None:
        return None
    numeric = float(value)
    if (not np.isfinite(numeric) or not numeric.is_integer() or numeric < 1):
        raise ValueError("%s must be a positive integer or None" % name)
    return int(numeric)


def experiment_variant(config):
    if config.partition_mode == "flat":
        partition = "flat-br"
    elif config.random_label_clusters:
        partition = "random-clusters"
    elif config.partition_mode == "frozen":
        partition = "frozen-clusters"
    elif config.enable_global_trigger and config.enable_cohesion_trigger:
        partition = "q-plus-cohesion"
    elif config.enable_global_trigger:
        partition = "q-only"
    elif config.enable_cohesion_trigger:
        partition = "cohesion-only"
    else:
        partition = "triggers-disabled"
    def preprocessing_variant(mode, decay, floor, clip_value):
        if mode not in {"sparse_rms", "rms"}:
            return mode.replace("_", "-")
        clip = (
            "none" if clip_value is None
            else "%g" % clip_value
        )
        return "%s-d%g-floor%g-clip%s" % (
            mode.replace("_", "-"),
            decay,
            floor,
            clip,
        )

    decision = config.decision_mode.replace("_", "-")
    activation_mode = preprocessing_variant(
        config.activation_preprocessing,
        config.activation_scaler_decay,
        config.activation_scaler_floor,
        config.activation_scaler_clip,
    )
    stage2_mode = preprocessing_variant(
        config.stage2_preprocessing,
        config.stage2_scaler_decay,
        config.stage2_scaler_floor,
        config.stage2_scaler_clip,
    )
    adwin = (
        "adwin-d%g-clock%d-window%d-%s-"
        "predictor-replay-preserve-partition" % (
            config.adwin_delta,
            config.adwin_clock,
            config.adwin_retrain_window_size,
            (
                "worse-only" if config.adwin_deterioration_only
                else "two-sided"
            ),
        )
        if config.enable_adwin else "adwin-off"
    )
    return (
        "no-feature-clusters_%s_logistic-activation-threshold-%g-margin-%d_"
        "gamma-%g_%s_%s_activator-lr%g-l2%g-%s_stage2-%s"
    ) % (
        partition,
        config.gate_threshold,
        config.gate_margin,
        config.stage_coupling_gamma,
        decision,
        adwin,
        config.activation_learning_rate,
        config.activation_l2,
        activation_mode,
        stage2_mode,
    )


def run_experiment_realdata(
    arff_path,
    dataset_name,
    show_progress=True,
    config=None,
    injected_drift_sample=None,
    max_samples=None,
    architecture="two_stage",
    bucket_max=16,
    burn_in=50,
    model_observer=None,
    metric_interval=None,
    metric_observer=None,
):
    """Run full-stream test-then-train evaluation with bounded memory.

    ``architecture="selective"`` evaluates SelectiveCLASP; ``config=None`` then
    selects ``selective_config()`` and a dict config overrides those defaults.
    ``bucket_max`` and ``burn_in`` apply to the selective architecture only.
    ``metric_interval`` and ``metric_observer`` stream performance checkpoints
    with the same semantics as :func:`run_experiment_stream`.
    """
    schema = inspect_arff_schema(arff_path)
    return run_experiment_stream(
        iter_arff_rows(arff_path, schema), dataset_name,
        n_features=schema.n_features, n_labels=schema.n_labels,
        show_progress=show_progress, config=config,
        injected_drift_sample=injected_drift_sample, max_samples=max_samples,
        architecture=architecture, bucket_max=bucket_max, burn_in=burn_in,
        model_observer=model_observer,
        metric_interval=metric_interval, metric_observer=metric_observer,
    )


def run_experiment_stream(
    rows,
    dataset_name,
    *,
    n_features,
    n_labels,
    show_progress=True,
    config=None,
    injected_drift_sample=None,
    max_samples=None,
    architecture="two_stage",
    bucket_max=16,
    burn_in=50,
    model_observer=None,
    metric_interval=None,
    metric_observer=None,
):
    """Evaluate numeric (features, labels) rows, predicting before learning.

    An optional read-only ``model_observer(model)`` runs at initialization and
    after each learned row, for streaming partition audits without retaining
    examples. Its overhead is included in the reported elapsed time.

    With ``metric_observer(checkpoint)`` and a positive ``metric_interval``,
    emit cumulative and nonoverlapping-window metrics after each interval and
    the final partial interval. Each dict contains every prequential metric,
    total ``n_samples``, ``metric_scope``, and 1-based inclusive ``window_start``
    and ``window_end`` with ``n_window_samples`` (the range covers the full
    prefix for cumulative metrics). ``elapsed_seconds`` is wall time through
    learning and metric evaluation, including earlier callback overhead. Both
    scopes use the same prediction made before learning. History is delivered
    only to the callback, never retained or added to the result. Without a
    callback, history collection is disabled.
    """
    if architecture not in ARCHITECTURES:
        raise ValueError(
            "architecture must be one of %s" % ", ".join(ARCHITECTURES)
        )
    if isinstance(metric_interval, (bool, np.bool_)):
        raise ValueError("metric_interval must be a positive integer or None")
    metric_interval = _positive_integer_or_none(metric_interval, "metric_interval")
    if metric_observer is not None:
        if metric_interval is None:
            raise ValueError("metric_observer requires metric_interval")
        if not callable(metric_observer):
            raise TypeError("metric_observer must be callable")
    selective = architecture == "selective"
    started_at = perf_counter()
    print("\n%s" % ("=" * 60))
    print("Dataset: %s" % dataset_name)
    print("%s" % ("=" * 60))

    injected_drift_sample = _positive_integer_or_none(
        injected_drift_sample, "injected_drift_sample"
    )
    max_samples = _positive_integer_or_none(max_samples, "max_samples")
    if config is None:
        config = selective_config() if selective else TwoStageConfig()
    elif isinstance(config, dict):
        config = selective_config(**config) if selective else TwoStageConfig(**config)

    if selective:
        model = SelectiveCLASP(
            n_labels=n_labels, config=config,
            bucket_max=bucket_max, burn_in=burn_in,
        )
    else:
        model = TwoStageMLDynED(n_labels=n_labels, config=config)
    if injected_drift_sample is not None:
        model.watch_trigger_fires_from(injected_drift_sample)
    if model_observer is not None:
        model_observer(model)
    variant = experiment_variant(model.config)
    if selective:
        variant = "selective-clasp_bucket%d_burnin%d_%s" % (
            bucket_max, burn_in, variant,
        )

    print("   Architecture: %s" % type(model).__name__)
    print("   Protocol: full-stream test-then-train")
    print("   Features: %d, Labels: %d" % (n_features, n_labels))
    metric_tracker = PrequentialMultilabelMetrics(n_labels)
    window_tracker = (
        PrequentialMultilabelMetrics(n_labels)
        if metric_observer is not None else None
    )
    window_start = 1
    n_processed = 0

    def emit_metric_checkpoint():
        cumulative_metrics = metric_tracker.compute()
        window_metrics = window_tracker.compute()
        elapsed_seconds = perf_counter() - started_at
        for scope, first_sample, values in (
            ("cumulative", 1, cumulative_metrics),
            ("window", window_start, window_metrics),
        ):
            metric_observer({
                **values,
                "n_samples": n_processed,
                "elapsed_seconds": elapsed_seconds,
                "metric_scope": scope,
                "window_start": first_sample,
                "window_end": n_processed,
                "n_window_samples": values["n_samples"],
            })

    if max_samples is not None:
        rows = islice(rows, max_samples)
    rows = tqdm(
        rows,
        desc="   Test-then-train",
        disable=not show_progress,
    )
    for x, y_true in rows:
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
    print("   Processed samples: %d" % n_total)
    print(
        "   Subset Acc: %.2f%%, Hamming Score: %.4f, Ex-F1: %.4f, "
        "Micro-F1: %.4f, AP: %.4f, Rank Loss: %.4f, "
        "ADWIN accepted responses: %d"
        % (
            metrics["subset_accuracy"] * 100.0,
            metrics["hamming_score"],
            metrics["example_f1"],
            metrics["micro_f1"],
            metrics["average_precision"],
            metrics["ranking_loss"],
            model.adwin_drift_count,
        )
    )

    result = {
        "dataset": dataset_name,
        "model": type(model).__name__,
        "architecture": architecture,
        "architecture_version": model.ARCHITECTURE_VERSION,
        "bucket_max": bucket_max if selective else None,
        "burn_in": burn_in if selective else None,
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
    diagnostics = model.diagnostics()
    error = diagnostics["error_decomposition"]
    compute = diagnostics["compute"]
    thresholds = diagnostics["thresholds"]
    result.update({
        "label_miss_rate": error["label_miss_rate"],
        "activation_cluster_miss_rate": error[
            "activation_cluster_miss_rate"
        ],
        "activation_label_miss_rate": error[
            "activation_label_miss_rate"
        ],
        "br_label_miss_rate": error["br_label_miss_rate"],
        "activation_missed_clusters": error[
            "activation_missed_clusters"
        ],
        "activation_missed_labels": error[
            "activation_missed_labels"
        ],
        "br_missed_labels": error["br_missed_labels"],
        "false_negative_labels": error["missed_labels"],
        "false_positive_activated_clusters": error[
            "false_positive_activated_clusters"
        ],
        "feature_microclusters_enabled": False,
        "activators_scored": compute["activators_scored"],
        "activators_trained": compute["activators_trained"],
        "labels_scored": compute["labels_scored"],
        "labels_trained": compute["labels_trained"],
        "scoring_fraction_of_flat": safe_divide(
            compute["labels_scored"], compute["flat_scoring_equivalent"]
        ).item(),
        "training_fraction_of_flat": safe_divide(
            compute["labels_trained"], compute["flat_training_equivalent"]
        ).item(),
        # Classifier evaluations including activators, relative to flat BR.
        "total_scoring_fraction_of_flat": safe_divide(
            compute["activators_scored"] + compute["labels_scored"],
            compute["flat_scoring_equivalent"],
        ).item(),
        "total_training_fraction_of_flat": safe_divide(
            compute["activators_trained"] + compute["labels_trained"],
            compute["flat_training_equivalent"],
        ).item(),
        "cooccurrence_decay": model.config.cooccurrence_decay,
        "forced_recluster_interval": model.config.forced_recluster_interval,
        "final_gamma": model.config.stage_coupling_gamma,
        "activation_threshold": model.config.gate_threshold,
        "activation_margin": model.config.gate_margin,
        "activation_learning_rate": model.config.activation_learning_rate,
        "activation_l2": model.config.activation_l2,
        "activation_preprocessing": model.config.activation_preprocessing,
        "activation_scaler_decay": model.config.activation_scaler_decay,
        "activation_scaler_clip": model.config.activation_scaler_clip,
        "activation_scaler_floor": model.config.activation_scaler_floor,
        "stage2_preprocessing": model.config.stage2_preprocessing,
        "stage2_scaler_decay": model.config.stage2_scaler_decay,
        "stage2_scaler_clip": model.config.stage2_scaler_clip,
        "stage2_scaler_floor": model.config.stage2_scaler_floor,
        "decision_mode": model.config.decision_mode,
        "final_top_h": diagnostics["decision"]["top_h"]["h"],
        "partition_mode": model.config.partition_mode,
        "random_label_clusters": model.config.random_label_clusters,
        "global_trigger_enabled": model.config.enable_global_trigger,
        "cohesion_trigger_enabled": model.config.enable_cohesion_trigger,
        "threshold_history_observations": thresholds["history_size"],
        "threshold_history_capacity": thresholds["history_capacity"],
        "threshold_partition_resets": thresholds["partition_resets"],
        "threshold_optimization_attempts": thresholds[
            "optimization_attempts"
        ],
        "threshold_successful_updates": thresholds["successful_updates"],
        "adwin_enabled": model.config.enable_adwin,
        "adwin_delta": model.config.adwin_delta,
        "adwin_clock": model.config.adwin_clock,
        "adwin_retrain_window_size": (
            model.config.adwin_retrain_window_size
        ),
        "adwin_deterioration_only": (
            model.config.adwin_deterioration_only
        ),
    })
    result.update(compact_model_diagnostics(
        model, injected_drift_sample=injected_drift_sample
    ))
    result["duration_seconds"] = perf_counter() - started_at
    print("   Elapsed time: %s" % format_duration(
        result["duration_seconds"]
    ))
    return result


def run_experiment_worker(
    arff_path, dataset_name, config=None, injected_drift_sample=None,
    max_samples=None, architecture="two_stage", bucket_max=16, burn_in=50,
):
    log = io.StringIO()
    with redirect_stdout(log):
        result = run_experiment_realdata(
            arff_path,
            dataset_name,
            show_progress=False,
            config=config,
            injected_drift_sample=injected_drift_sample,
            max_samples=max_samples,
            architecture=architecture,
            bucket_max=bucket_max,
            burn_in=burn_in,
        )
    return result, log.getvalue()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Prequential evaluation on real datasets. Runs SelectiveCLASP by "
            "default; --architecture two-stage runs the original TwoStageMLDynED."
        )
    )
    parser.add_argument(
        "--architecture", choices=("selective", "two-stage"),
        default="selective",
        help=(
            "selective: SelectiveCLASP from dyned_selective (default); "
            "two-stage: the original TwoStageMLDynED. Settings left unset use "
            "the chosen architecture's defaults."
        ),
    )
    parser.add_argument(
        "--bucket-max", type=int, default=16,
        help="Selective only: largest rare-label bucket; below 2 disables buckets.",
    )
    parser.add_argument(
        "--burn-in", type=int, default=50,
        help="Selective only: updates during which a new cluster is always admitted.",
    )
    parser.add_argument("--datasets-path", default=DEFAULT_DATASETS_PATH)
    parser.add_argument(
        "--dataset", action="append", default=None,
        help="Run only this dataset filename or stem; repeat for several.",
    )
    parser.add_argument(
        "--activation-learning-rate", type=float, default=0.02,
        help="Learning rate for each label-cluster activation model.",
    )
    parser.add_argument(
        "--activation-l2", type=float, default=0.001,
        help="L2 regularization for label-cluster activation models.",
    )
    parser.add_argument(
        "--activation-preprocessing",
        choices=("sparse-rms", "rms", "none"),
        default="sparse-rms",
        help=(
            "Cluster-activation feature input: modal sparse-safe RMS "
            "scaling (default), plain RMS, or raw features."
        ),
    )
    parser.add_argument("--activation-scaler-decay", type=float, default=0.0)
    parser.add_argument("--activation-scaler-floor", type=float, default=0.01)
    parser.add_argument("--activation-scaler-clip", type=float, default=10.0)
    parser.add_argument(
        "--activation-threshold", type=float, default=None,
        help="Gate threshold. Default: 0.1 selective, 0.02 two-stage.",
    )
    parser.add_argument(
        "--activation-margin", type=int, default=None,
        help="Top-r gate margin. Default: 0 selective, 2 two-stage.",
    )
    parser.add_argument(
        "--gamma", type=float, default=None,
        help="Stage coupling exponent. Default: 0 selective, 0.5 two-stage.",
    )
    parser.add_argument(
        "--cooccurrence-decay", type=float, default=None,
        help="Label co-occurrence forgetting rate. Default: 0 selective, 0.005 two-stage.",
    )
    parser.add_argument(
        "--stage2-preprocessing",
        choices=("sparse-rms", "rms", "none"),
        default="sparse-rms",
        help=(
            "Stage-2 feature input: modal sparse-safe RMS scaling "
            "(default), plain RMS, or raw features."
        ),
    )
    parser.add_argument("--stage2-scaler-decay", type=float, default=0.0)
    parser.add_argument("--stage2-scaler-floor", type=float, default=0.01)
    parser.add_argument("--stage2-scaler-clip", type=float, default=10.0)
    parser.add_argument(
        "--decision", choices=("threshold", "top-h"),
        default="threshold",
    )
    parser.add_argument("--top-h-initial-cardinality", type=int, default=1)
    parser.add_argument(
        "--partition-mode",
        choices=("adaptive", "frozen", "flat"),
        default="adaptive",
    )
    parser.add_argument("--random-label-clusters", action="store_true")
    global_trigger = parser.add_mutually_exclusive_group()
    global_trigger.add_argument(
        "--enable-global-trigger",
        dest="enable_global_trigger",
        action="store_true",
        help="Enable global partition-fitness drift detection (off by default).",
    )
    global_trigger.add_argument(
        "--disable-global-trigger",
        dest="enable_global_trigger",
        action="store_false",
        help="Disable global partition-fitness drift detection.",
    )
    parser.set_defaults(enable_global_trigger=False)
    cohesion_trigger = parser.add_mutually_exclusive_group()
    cohesion_trigger.add_argument(
        "--enable-cohesion-trigger",
        dest="enable_cohesion_trigger",
        action="store_true",
        help="Enable cohesion-based cluster splitting (off by default).",
    )
    cohesion_trigger.add_argument(
        "--disable-cohesion-trigger",
        dest="enable_cohesion_trigger",
        action="store_false",
        help="Disable cohesion-based cluster splitting.",
    )
    parser.set_defaults(enable_cohesion_trigger=False)
    parser.add_argument(
        "--forced-recluster-interval", type=int, default=None,
        help=(
            "Samples between full re-clusterings; 0 disables. "
            "Default: 1000 selective, disabled two-stage."
        ),
    )
    parser.add_argument(
        "--disable-adwin", action="store_true",
        help="Disable ADWIN performance-drift detection and model retraining.",
    )
    parser.add_argument(
        "--adwin-delta", type=float, default=0.002,
        help="ADWIN confidence delta; smaller values are less sensitive.",
    )
    parser.add_argument(
        "--adwin-clock", type=int, default=32,
        help="Number of examples between ADWIN change checks.",
    )
    parser.add_argument(
        "--adwin-retrain-window-size", type=int, default=1000,
        help=(
            "Maximum recent examples retained for predictor and decision-"
            "state replay after an accepted ADWIN alarm."
        ),
    )
    parser.add_argument(
        "--adwin-two-sided", action="store_true",
        help=(
            "Retrain for both error increases and decreases; by default only "
            "performance deterioration triggers predictor replay. The label "
            "partition is preserved."
        ),
    )
    parser.add_argument(
        "--injected-drift-sample", type=int, default=None,
        help="Optional known drift index for trigger time-to-fire reporting.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Optional positive per-dataset stream limit for quick experiments.",
    )
    parser.add_argument(
        "--workers", type=int, default=PARALLEL_DATASET_WORKERS,
        help="Dataset workers; defaults to one for bounded memory.",
    )
    return parser.parse_args(argv)


def _architecture_defaults(architecture):
    """Values used for the architecture-dependent options left unset."""
    if architecture == "selective":
        return dict(SELECTIVE_DEFAULTS)
    base = TwoStageConfig()
    return {name: getattr(base, name) for name in SELECTIVE_DEFAULTS}


def main(argv=None):
    args = parse_args(argv)
    architecture = args.architecture.replace("-", "_")
    defaults = _architecture_defaults(architecture)

    def chosen(value, name):
        return defaults[name] if value is None else value

    forced_recluster_interval = chosen(
        args.forced_recluster_interval, "forced_recluster_interval"
    )
    if forced_recluster_interval == 0:
        forced_recluster_interval = None
    print("=" * 60)
    print(
        "Selective CLASP" if architecture == "selective"
        else "No-Feature-Clusters ML-DynED"
    )
    print("Prequential Evaluation on Real Datasets")
    print("=" * 60)
    print("Source: %s" % PROJECT_DIR)
    print("ADWIN adapter: %s" % ADWIN_IMPLEMENTATION_VERSION)
    print("ADWIN source: %s" % ADWIN_SOURCE_PATH)

    datasets_path = args.datasets_path
    if not os.path.isdir(datasets_path):
        raise FileNotFoundError(
            "Dataset directory not found: %s" % datasets_path
        )
    arff_files = [f for f in os.listdir(datasets_path) if f.endswith('.arff')]
    arff_files.sort()

    if args.dataset:
        requested = {
            value.lower() if value.lower().endswith(".arff")
            else (value + ".arff").lower()
            for value in args.dataset
        }
        arff_files = [name for name in arff_files if name.lower() in requested]
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {f}")
    
    if not arff_files:
        raise ValueError("No matching ARFF datasets found.")

    config = TwoStageConfig(
        activation_learning_rate=args.activation_learning_rate,
        activation_l2=args.activation_l2,
        activation_preprocessing=(
            args.activation_preprocessing.replace("-", "_")
        ),
        activation_scaler_decay=args.activation_scaler_decay,
        activation_scaler_floor=args.activation_scaler_floor,
        activation_scaler_clip=args.activation_scaler_clip,
        gate_threshold=chosen(args.activation_threshold, "gate_threshold"),
        gate_margin=chosen(args.activation_margin, "gate_margin"),
        stage_coupling_gamma=chosen(args.gamma, "stage_coupling_gamma"),
        cooccurrence_decay=chosen(args.cooccurrence_decay, "cooccurrence_decay"),
        stage2_preprocessing=args.stage2_preprocessing.replace("-", "_"),
        stage2_scaler_decay=args.stage2_scaler_decay,
        stage2_scaler_floor=args.stage2_scaler_floor,
        stage2_scaler_clip=args.stage2_scaler_clip,
        decision_mode=args.decision.replace("-", "_"),
        top_h_initial_cardinality=args.top_h_initial_cardinality,
        partition_mode=args.partition_mode,
        random_label_clusters=args.random_label_clusters,
        enable_global_trigger=args.enable_global_trigger,
        enable_cohesion_trigger=args.enable_cohesion_trigger,
        forced_recluster_interval=forced_recluster_interval,
        enable_adwin=not args.disable_adwin,
        adwin_delta=args.adwin_delta,
        adwin_clock=args.adwin_clock,
        adwin_retrain_window_size=args.adwin_retrain_window_size,
        adwin_deterioration_only=not args.adwin_two_sided,
        random_state=42,
    )
    if config.enable_adwin:
        print("\nADWIN backend: %s" % ADWIN_IMPLEMENTATION_VERSION)
    print("\nArchitecture: %s" % architecture)
    print("Variant: %s" % experiment_variant(config))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    prefix = "selective" if architecture == "selective" else "twostage"
    output_file = f'results_{prefix}_realdata_{timestamp}.csv'
    run_options = {
        "architecture": architecture,
        "bucket_max": args.bucket_max,
        "burn_in": args.burn_in,
    }
    
    results = []
    dataset_order = {f.replace('.arff', ''): i for i, f in enumerate(arff_files)}

    def save_results():
        ordered = sorted(results, key=lambda r: dataset_order.get(r['dataset'], len(dataset_order)))
        pd.DataFrame(ordered).to_csv(output_file, index=False)
        print(f"   [Saved to {output_file}]")

    if args.workers <= 1 or len(arff_files) <= 1:
        for arff_file in arff_files:
            arff_path = os.path.join(datasets_path, arff_file)
            dataset_name = arff_file.replace('.arff', '')
            results.append(run_experiment_realdata(
                arff_path,
                dataset_name,
                config=config,
                injected_drift_sample=args.injected_drift_sample,
                max_samples=args.max_samples,
                **run_options,
            ))
            save_results()
    else:
        worker_count = 1
        print(f"\nRunning up to {worker_count} datasets at the same time")
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    run_experiment_worker,
                    os.path.join(datasets_path, arff_file),
                    arff_file.replace('.arff', ''),
                    config,
                    args.injected_drift_sample,
                    args.max_samples,
                    run_options["architecture"],
                    run_options["bucket_max"],
                    run_options["burn_in"],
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

    results_df = pd.DataFrame(
        sorted(results, key=lambda r: dataset_order.get(r['dataset'], len(dataset_order)))
    )
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    print("\n" + "=" * 152)
    print("SUMMARY OF RESULTS")
    print("=" * 152)
    print(
        f"{'Dataset':<15} {'S.Acc':>8} {'H.Sco':>8} {'Ex.Acc':>8} "
        f"{'Ex.Pre':>8} {'Ex.Rec':>8} {'Ex.F1':>8} {'Mi.F1':>8} "
        f"{'Ma.F1':>8} {'ADWIN':>8} {'Elapsed':>11}"
    )
    print("-" * 152)
    for _, row in results_df.iterrows():
        print(f"{row['dataset']:<15} {row['subset_accuracy']:>8.4f} {row['hamming_score']:>8.4f} "
              f"{row['example_accuracy']:>8.4f} {row['example_precision']:>8.4f} "
              f"{row['example_recall']:>8.4f} {row['example_f1']:>8.4f} "
              f"{row['micro_f1']:>8.4f} {row['macro_f1']:>8.4f} "
              f"{row['adwin_drift_count']:>8} "
              f"{format_duration(row['duration_seconds']):>11}")
    print("-" * 152)
    
    print(f"{'AVERAGE':<15} {results_df['subset_accuracy'].mean():>8.4f} {results_df['hamming_score'].mean():>8.4f} "
          f"{results_df['example_accuracy'].mean():>8.4f} {results_df['example_precision'].mean():>8.4f} "
          f"{results_df['example_recall'].mean():>8.4f} {results_df['example_f1'].mean():>8.4f} "
          f"{results_df['micro_f1'].mean():>8.4f} {results_df['macro_f1'].mean():>8.4f} "
          f"{results_df['adwin_drift_count'].mean():>8.1f} "
          f"{format_duration(results_df['duration_seconds'].mean()):>11}")
    print("=" * 152)


if __name__ == "__main__":
    main()
