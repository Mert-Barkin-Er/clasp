import argparse
from dataclasses import replace
import tempfile
import uuid
import numpy as np
import pandas as pd
from dyned_adwin import ADWIN_IMPLEMENTATION_VERSION, ADWIN_SOURCE_PATH
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
from main_realdata import experiment_variant, preflight_adwin
import os
from datetime import datetime


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_PATH = os.path.join(PROJECT_DIR, "datasets")
SYNTHETIC_DATASET_NAMES = (
    "SynRBFRec.arff",
    "SynRBFInc.arff",
    "SynHPSud.arff",
    "SynHPRec.arff",
    "SynHPInc.arff",
)
_ADWIN_PREFLIGHT_ERRORS = (
    ImportError,
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    SystemError,
)


def _adwin_delta(value):
    numeric = float(value)
    if not np.isfinite(numeric) or not 0.0 < numeric < 1.0:
        raise argparse.ArgumentTypeError(
            "ADWIN delta must be finite and lie in (0, 1)"
        )
    return numeric


def _positive_integer(value):
    numeric = float(value)
    if (
        not np.isfinite(numeric)
        or not numeric.is_integer()
        or numeric < 1
    ):
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return int(numeric)


def discover_synthetic_arffs(datasets_path, requested=None):
    """Resolve the project's five synthetic streams in a stable order."""
    directory = os.path.abspath(datasets_path)
    if not os.path.isdir(directory):
        raise FileNotFoundError(
            "Synthetic dataset directory not found: %s" % directory
        )

    available = {
        name.lower(): name
        for name in os.listdir(directory)
        if name.lower().endswith(".arff")
    }
    selected = list(SYNTHETIC_DATASET_NAMES)
    if requested:
        requested_names = {
            (name if name.lower().endswith(".arff") else name + ".arff").lower()
            for name in requested
        }
        known = {name.lower() for name in SYNTHETIC_DATASET_NAMES}
        unknown = sorted(requested_names - known)
        if unknown:
            raise ValueError(
                "Unknown synthetic dataset(s): %s. Expected one of: %s"
                % (
                    ", ".join(unknown),
                    ", ".join(SYNTHETIC_DATASET_NAMES),
                )
            )
        selected = [
            name for name in selected if name.lower() in requested_names
        ]

    missing = [name for name in selected if name.lower() not in available]
    if missing:
        raise FileNotFoundError(
            "Missing synthetic dataset file(s) in %s: %s"
            % (directory, ", ".join(missing))
        )
    return [
        os.path.join(directory, available[name.lower()]) for name in selected
    ]


def _canonical_synthetic_stem(filepath):
    filename = os.path.basename(filepath).lower()
    canonical = next(
        name for name in SYNTHETIC_DATASET_NAMES
        if name.lower() == filename
    )
    return os.path.splitext(canonical)[0]


def _save_results(results, output_file):
    """Atomically replace the CSV with all successfully completed arms."""
    directory = os.path.dirname(os.path.abspath(output_file))
    descriptor, temporary = tempfile.mkstemp(
        prefix=os.path.basename(output_file) + ".",
        suffix=".tmp",
        dir=directory,
    )
    os.close(descriptor)
    try:
        pd.DataFrame(results).to_csv(temporary, index=False)
        os.replace(temporary, output_file)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _synthetic_output_filename():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return "results_twostage_synthdata_%s_%s.csv" % (
        timestamp,
        uuid.uuid4().hex,
    )


def load_synthetic_arff(filepath):
    """Compatibility loader backed by the shared metadata-aware decoder."""
    schema = inspect_arff_schema(filepath)
    rows = list(iter_arff_rows(filepath, schema))
    X = [features.tolist() for features, _ in rows]
    Y = [labels.tolist() for _, labels in rows]
    return X, Y, list(schema.feature_names), list(schema.label_names)


def run_experiment(
    filepath, dataset_name, batch_train_ratio=0.0, config=None,
):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")

    if (not np.isfinite(batch_train_ratio) or
            not 0.0 <= batch_train_ratio < 1.0):
        raise ValueError("batch_train_ratio must lie in [0, 1).")
    schema = inspect_arff_schema(filepath)
    n_labels = schema.n_labels
    n_features = schema.n_features

    # A fractional warm-up requires the stream length. The default pure
    # prequential path remains a single pass.
    n_samples_hint = None
    if batch_train_ratio > 0.0:
        n_samples_hint = sum(1 for _ in iter_arff_rows(filepath, schema))
    batch_size = (
        0 if n_samples_hint is None
        else int(n_samples_hint * batch_train_ratio)
    )

    print(f"   Features: {n_features}, Labels: {n_labels}")
    
    np.random.seed(42)
    if config is None:
        config = TwoStageConfig(
            random_state=42,
            adwin_deterioration_only=False,
        )
    elif isinstance(config, dict):
        config_values = {
            "random_state": 42,
            "adwin_deterioration_only": False,
        }
        config_values.update(config)
        config = TwoStageConfig(**config_values)
    model = TwoStageMLDynED(n_labels=n_labels, config=config)

    if batch_size > 0:
        print(
            f"   Warm-up on {batch_size} samples "
            f"({batch_train_ratio*100:.0f}%)..."
        )
    print("   Test-then-train evaluation...")

    metrics_tracker = PrequentialMultilabelMetrics(n_labels)
    n_samples = 0
    n_preq = 0
    for i, (x, y_true) in enumerate(iter_arff_rows(filepath, schema)):
        n_samples += 1
        if i < batch_size:
            model.learn_one(x, y_true, record_metrics=False)
            continue

        trace = model.predict_detailed(x)
        y_pred = trace.prediction
        metrics_tracker.update(y_true, y_pred, trace.combined_scores)
        model.learn_one(x, y_true, prediction_trace=trace)
        n_preq += 1

        if n_preq % 10000 == 0:
            print(f"   Progress: {n_preq} evaluated samples")

    if n_samples == 0:
        raise ValueError("ARFF stream contains no data rows.")
    print(
        f"   Processed: {n_samples} samples "
        f"({batch_size} warm-up, {n_preq} evaluated)"
    )

    metric_values = metrics_tracker.compute()
    metric_count = metric_values.pop("n_samples")
    if metric_count != n_preq:
        raise RuntimeError("metric tracker sample count is inconsistent.")
    diagnostics = model.diagnostics()
    error_diagnostics = diagnostics["error_decomposition"]
    compute_diagnostics = diagnostics["compute"]

    adwin_diagnostics = diagnostics["adwin"]
    print(f"   Exact Match: {metric_values['exact_match_accuracy']*100:.4f}%, "
          f"Hamming Loss: {metric_values['hamming_loss']:.6f}, "
          f"Micro-F1: {metric_values['micro_f1']:.6f}, "
          f"AP: {metric_values['average_precision']:.6f}, "
          f"Rank Loss: {metric_values['ranking_loss']:.6f}, "
          f"Structural Drifts: {model.drift_count}")
    print(
        "   ADWIN: backend=%s, raw=%d, accepted=%d, "
        "classifier retrains=%d, cluster retrains=%d, "
        "replayed=%d, last drift=%s"
        % (
            adwin_diagnostics["backend"] or "disabled",
            adwin_diagnostics["raw_detections"],
            adwin_diagnostics["drifts"],
            adwin_diagnostics["classifier_retrains"],
            adwin_diagnostics["cluster_retrains"],
            adwin_diagnostics["replayed_samples"],
            adwin_diagnostics["last_drift_sample"],
        )
    )
    if adwin_diagnostics["event_history"]:
        timeline = ";".join(
            "%s:%s" % (event["sample_index"], event["replay_size"])
            for event in adwin_diagnostics["event_history"]
        )
        print("   ADWIN accepted timeline (sample:replay): %s" % timeline)

    result = {
        'dataset': dataset_name,
        'model': 'TwoStageMLDynED',
        'variant': experiment_variant(model.config),
        'adwin_arm': 'on' if model.config.enable_adwin else 'off',
        'protocol': 'full_stream_test_then_train' if batch_size == 0 else 'warmup_then_prequential',
        'n_samples': n_samples,
        'batch_train_samples': batch_size,
        'preq_eval_samples': n_preq,
        'n_features': n_features,
        'n_labels': n_labels,
        'feature_microclusters_enabled': False,
        'stage2_preprocessing': model.config.stage2_preprocessing,
        'stage2_scaler_decay': model.config.stage2_scaler_decay,
        'stage2_scaler_clip': model.config.stage2_scaler_clip,
        'stage2_scaler_floor': model.config.stage2_scaler_floor,
        'label_miss_rate': error_diagnostics['label_miss_rate'],
        'activation_cluster_miss_rate': error_diagnostics[
            'activation_cluster_miss_rate'
        ],
        'activation_label_miss_rate': error_diagnostics[
            'activation_label_miss_rate'
        ],
        'br_label_miss_rate': error_diagnostics['br_label_miss_rate'],
        'activation_missed_clusters': error_diagnostics[
            'activation_missed_clusters'
        ],
        'activation_missed_labels': error_diagnostics[
            'activation_missed_labels'
        ],
        'br_missed_labels': error_diagnostics['br_missed_labels'],
        'false_negative_labels': error_diagnostics['missed_labels'],
        'false_positive_activated_clusters': error_diagnostics[
            'false_positive_activated_clusters'
        ],
        'activators_scored': compute_diagnostics['activators_scored'],
        'activators_trained': compute_diagnostics['activators_trained'],
        'labels_scored': compute_diagnostics['labels_scored'],
        'labels_trained': compute_diagnostics['labels_trained'],
        'scoring_fraction_of_flat': (
            compute_diagnostics['labels_scored'] /
            compute_diagnostics['flat_scoring_equivalent']
            if compute_diagnostics['flat_scoring_equivalent'] else 0.0
        ),
        'training_fraction_of_flat': (
            compute_diagnostics['labels_trained'] /
            compute_diagnostics['flat_training_equivalent']
            if compute_diagnostics['flat_training_equivalent'] else 0.0
        ),
        'final_gamma': model.config.stage_coupling_gamma,
        'activation_threshold': model.config.gate_threshold,
        'activation_margin': model.config.gate_margin,
        'activation_learning_rate': model.config.activation_learning_rate,
        'activation_l2': model.config.activation_l2,
        'activation_preprocessing': model.config.activation_preprocessing,
        'activation_scaler_decay': model.config.activation_scaler_decay,
        'activation_scaler_clip': model.config.activation_scaler_clip,
        'activation_scaler_floor': model.config.activation_scaler_floor,
        'decision_mode': model.config.decision_mode,
        'final_top_h': diagnostics['decision']['top_h']['h'],
        'adwin_enabled': model.config.enable_adwin,
        'adwin_delta': model.config.adwin_delta,
        'adwin_clock': model.config.adwin_clock,
        'adwin_retrain_window_size': model.config.adwin_retrain_window_size,
        'adwin_deterioration_only': (
            model.config.adwin_deterioration_only
        ),
    }
    result.update(metric_values)
    result.update(compact_model_diagnostics(model))
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Prequential evaluation on the five project synthetic streams."
        )
    )
    parser.add_argument(
        "--datasets-path", default=DEFAULT_DATASETS_PATH,
        help="Directory containing the five synthetic ARFF files.",
    )
    parser.add_argument(
        "--dataset", action="append", default=None,
        help=(
            "Run one synthetic dataset filename or stem; repeat to select "
            "several."
        ),
    )
    adwin_mode = parser.add_mutually_exclusive_group()
    adwin_mode.add_argument(
        "--disable-adwin", action="store_true",
        help="Run without ADWIN detection or drift retraining.",
    )
    adwin_mode.add_argument(
        "--compare-adwin", action="store_true",
        help="Run matched ADWIN-on and ADWIN-off arms for each stream.",
    )
    parser.add_argument("--adwin-delta", type=_adwin_delta, default=0.002)
    parser.add_argument("--adwin-clock", type=_positive_integer, default=32)
    parser.add_argument(
        "--adwin-retrain-window-size",
        type=_positive_integer,
        default=1000,
    )
    adwin_direction = parser.add_mutually_exclusive_group()
    adwin_direction.add_argument(
        "--adwin-two-sided",
        dest="adwin_deterioration_only",
        action="store_false",
        help="Retrain on every ADWIN alarm (the synthetic-runner default).",
    )
    adwin_direction.add_argument(
        "--adwin-worse-only",
        dest="adwin_deterioration_only",
        action="store_true",
        help="Retrain only when ADWIN identifies a prediction-error increase.",
    )
    parser.set_defaults(adwin_deterioration_only=False)
    return parser.parse_args(argv)


def _print_summary(results_df):
    print("\n" + "=" * 145)
    print("SUMMARY OF RESULTS")
    print("=" * 145)
    print(
        f"{'Dataset':<11} {'Arm':<4} {'Exact %':>9} {'Hamming':>10} "
        f"{'Micro-F1':>10} {'Macro-F1':>10} {'Backend':>11} "
        f"{'Raw':>5} {'Accepted':>8} {'Cls':>5} {'Clust':>5} "
        f"{'Replay':>8} {'Last':>7}"
    )
    print("-" * 145)
    for _, row in results_df.iterrows():
        backend = row["adwin_backend"] if row["adwin_enabled"] else "off"
        last = row["adwin_last_drift_sample"]
        last_text = "-" if pd.isna(last) else str(int(last))
        print(
            f"{row['dataset']:<11} {row['adwin_arm']:<4} "
            f"{row['exact_match_accuracy']*100:>9.4f} "
            f"{row['hamming_loss']:>10.6f} "
            f"{row['micro_f1']:>10.6f} {row['macro_f1']:>10.6f} "
            f"{str(backend):>11} {row['adwin_raw_detection_count']:>5} "
            f"{row['adwin_drift_count']:>8} "
            f"{row['adwin_classifier_retrain_count']:>5} "
            f"{row['adwin_cluster_retrain_count']:>5} "
            f"{row['adwin_replayed_samples']:>8} {last_text:>7}"
        )
    print("=" * 145)


def _print_adwin_comparison(results_df):
    if set(results_df["adwin_arm"]) != {"on", "off"}:
        return
    print("\nADWIN ON - OFF metric deltas")
    print("(negative Hamming/Rank Loss and positive accuracy/F1/AP are better)")
    print(
        f"{'Dataset':<11} {'Exact pp':>11} {'Hamming':>11} "
        f"{'Micro-F1':>11} {'Macro-F1':>11} {'AP':>11} {'Rank Loss':>11}"
    )
    print("-" * 93)
    metrics = (
        "exact_match_accuracy", "hamming_loss", "micro_f1", "macro_f1",
        "average_precision", "ranking_loss",
    )
    for dataset_name in SYNTHETIC_DATASET_NAMES:
        stem = os.path.splitext(dataset_name)[0]
        rows = results_df[results_df["dataset"] == stem]
        if set(rows["adwin_arm"]) != {"on", "off"}:
            continue
        on = rows[rows["adwin_arm"] == "on"].iloc[0]
        off = rows[rows["adwin_arm"] == "off"].iloc[0]
        delta = [float(on[name]) - float(off[name]) for name in metrics]
        delta[0] *= 100.0
        print(
            f"{stem:<11} " + " ".join(f"{value:>+11.7f}" for value in delta)
        )
    print("-" * 93)


def main(argv=None):
    args = parse_args(argv)
    print("=" * 60)
    print("No-Feature-Clusters ML-DynED")
    print("Prequential Evaluation on Five Synthetic Datasets")
    print("=" * 60)
    print("Source: %s" % PROJECT_DIR)
    print("ADWIN adapter: %s" % ADWIN_IMPLEMENTATION_VERSION)
    print("ADWIN source: %s" % ADWIN_SOURCE_PATH)

    try:
        arff_files = discover_synthetic_arffs(
            args.datasets_path, requested=args.dataset
        )
    except (FileNotFoundError, ValueError) as error:
        print("\n%s" % error)
        return 2
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {os.path.basename(f)}")

    batch_train_ratio = 0.0
    print("\nProtocol: full-stream test-then-train evaluation")

    base_config = TwoStageConfig(
        enable_adwin=not args.disable_adwin,
        adwin_delta=args.adwin_delta,
        adwin_clock=args.adwin_clock,
        adwin_retrain_window_size=args.adwin_retrain_window_size,
        adwin_deterioration_only=args.adwin_deterioration_only,
        random_state=42,
    )
    if args.compare_adwin:
        arms = (
            ("on", replace(base_config, enable_adwin=True)),
            ("off", replace(base_config, enable_adwin=False)),
        )
    else:
        arm = "on" if base_config.enable_adwin else "off"
        arms = ((arm, base_config),)

    enabled_config = next(
        (config for _arm, config in arms if config.enable_adwin), None
    )
    if enabled_config is not None:
        try:
            backend = preflight_adwin(enabled_config)
        except _ADWIN_PREFLIGHT_ERRORS as error:
            print("\nADWIN initialization failed before dataset evaluation:")
            print("   %s" % error)
            return 1
        print("ADWIN backend: %s" % backend)
    else:
        print("ADWIN backend: disabled")
    print(
        "Arms: %s" % ", ".join("ADWIN-" + arm for arm, _config in arms)
    )
    
    output_file = _synthetic_output_filename()
    
    results = []
    evaluation_failures = 0
    for filepath in arff_files:
        dataset_name = _canonical_synthetic_stem(filepath)
        for arm, config in arms:
            print("\nArm: ADWIN-%s" % arm)
            try:
                result = run_experiment(
                    filepath,
                    dataset_name,
                    batch_train_ratio=batch_train_ratio,
                    config=config,
                )
            except Exception as e:
                print(f"   ERROR: {e}")
                evaluation_failures += 1
                continue

            try:
                _save_results(results + [result], output_file)
            except (OSError, ValueError) as error:
                print("   ERROR saving results: %s" % error)
                print("   Evaluation stopped to avoid an incomplete CSV.")
                return 1
            results.append(result)
            print(f"   [Saved to {output_file}]")
    
    if not results:
        print(f"\nNo successful dataset runs. No results were written to {output_file}")
        return 1

    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    _print_summary(results_df)
    _print_adwin_comparison(results_df)
    return 1 if evaluation_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
