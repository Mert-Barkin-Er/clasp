import argparse
from dataclasses import replace
import hashlib
import uuid
import numpy as np
import pandas as pd
from dyned_adwin import ADWIN_IMPLEMENTATION_VERSION, ADWIN_SOURCE_PATH
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
from main_realdata import experiment_variant, format_duration
import os
from datetime import datetime
from time import perf_counter


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_PATH = os.path.join(PROJECT_DIR, "datasets")
SYNTHETIC_DATASET_NAMES = (
    "SynRBFRec.arff",
    "SynRBFInc.arff",
    "SynHPSud.arff",
    "SynHPRec.arff",
    "SynHPInc.arff",
)

# Numeric best-per-row envelope reproduced in the supplied iHOMER+ benchmark
# table (also published in the thesis appendix tables 7.2--7.5). Hamming is
# minimized; the other three metrics are maximized.
# The table's generic Accuracy column is intentionally excluded because its
# implementation conflicts with the paper's stated Jaccard definition.
SYNTHETIC_SOTA_TARGETS = {
    "SynHPRec": {
        "macro_f1": 0.3639,
        "micro_f1": 0.4678,
        "hamming_loss": 0.2231,
        "subset_accuracy": 0.1011,
    },
    "SynHPInc": {
        "macro_f1": 0.2497,
        "micro_f1": 0.2582,
        "hamming_loss": 0.2411,
        "subset_accuracy": 0.0393,
    },
    "SynHPSud": {
        "macro_f1": 0.3597,
        "micro_f1": 0.3954,
        "hamming_loss": 0.2659,
        "subset_accuracy": 0.0398,
    },
    "SynRBFRec": {
        "macro_f1": 0.3710,
        "micro_f1": 0.3743,
        "hamming_loss": 0.0793,
        "subset_accuracy": 0.0988,
    },
    "SynRBFInc": {
        "macro_f1": 0.2866,
        "micro_f1": 0.3099,
        "hamming_loss": 0.0727,
        "subset_accuracy": 0.1042,
    },
}

SYNTHETIC_BENCHMARK_SPECS = {
    "SynRBFRec": {
        "sha256": "bb4fd41251f298d2bd23886fcebf150c2e0eb71fdd4d643ed671a4a2e322cb63",
        "n_features": 80, "n_labels": 25,
    },
    "SynRBFInc": {
        "sha256": "bfa729bc40f54091847d051a9c4ca8b409740a0892c5bed481b28b73b7a084a3",
        "n_features": 80, "n_labels": 25,
    },
    "SynHPSud": {
        "sha256": "1325c884f50407883866b7d595260e10e66b4907823b74ab0485ef4679f7033a",
        "n_features": 30, "n_labels": 8,
    },
    "SynHPRec": {
        "sha256": "74c11899682395bddf25569deb2e85e026aba9ba399d40db85facedbcb6fb76e",
        "n_features": 30, "n_labels": 8,
    },
    "SynHPInc": {
        "sha256": "22a03948d57aad6915c30ee8fee78adbca689c3f37895a4ba5058caf7bd4fb55",
        "n_features": 30, "n_labels": 8,
    },
}

# Published values have four decimal places; sub-half-unit differences at
# that precision are not defensible as wins.
SOTA_ROUNDING_TOLERANCE = 0.00005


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
    pd.DataFrame(results).to_csv(output_file, index=False)


def _file_sha256(filepath):
    digest = hashlib.sha256()
    with open(filepath, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    started_at = perf_counter()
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
        "   ADWIN: backend=%s, scope=%s, raw=%d, accepted=%d, "
        "classifier retrains=%d, cluster retrains=%d, "
        "replayed=%d, last drift=%s"
        % (
            adwin_diagnostics["backend"] or "disabled",
            adwin_diagnostics["response_scope"],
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
        'dataset_sha256': _file_sha256(filepath),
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
    result['duration_seconds'] = perf_counter() - started_at
    print("   Elapsed time: %s" % format_duration(
        result['duration_seconds']
    ))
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
        help=(
            "Replay fresh predictor and decision state on every ADWIN alarm "
            "while preserving the partition (the synthetic-runner default)."
        ),
    )
    adwin_direction.add_argument(
        "--adwin-worse-only",
        dest="adwin_deterioration_only",
        action="store_true",
        help=(
            "Replay fresh predictor and decision state only when ADWIN "
            "identifies a prediction-error increase; preserve the partition."
        ),
    )
    parser.set_defaults(adwin_deterioration_only=False)
    return parser.parse_args(argv)


def _print_summary(results_df):
    print("\n" + "=" * 157)
    print("SUMMARY OF RESULTS")
    print("=" * 157)
    print(
        f"{'Dataset':<11} {'Arm':<4} {'Exact %':>9} {'Hamming':>10} "
        f"{'Micro-F1':>10} {'Macro-F1':>10} {'Backend':>11} "
        f"{'Raw':>5} {'Accepted':>8} {'Cls':>5} {'Clust':>5} "
        f"{'Replay':>8} {'Last':>7} {'Elapsed':>11}"
    )
    print("-" * 157)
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
            f"{row['adwin_replayed_samples']:>8} {last_text:>7} "
            f"{format_duration(row['duration_seconds']):>11}"
        )
    print("=" * 157)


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


def _print_sota_comparison(results_df):
    """Compare definition-aligned metrics with the published row envelope."""
    required = {
        "dataset", "adwin_arm", "macro_f1", "micro_f1",
        "hamming_loss", "subset_accuracy", "dataset_sha256", "protocol",
        "n_samples", "preq_eval_samples", "batch_train_samples",
        "n_features", "n_labels",
    }
    if not required.issubset(results_df.columns):
        return
    print("\nPublished synthetic SOTA envelope: signed margins")
    print("(positive is better; Accuracy is omitted because its definition conflicts)")
    print(
        f"{'Dataset':<11} {'Arm':<4} {'Macro-F1':>11} "
        f"{'Micro-F1':>11} {'Hamming':>11} {'Subset':>11} {'W/T':>7}"
    )
    print("-" * 75)
    for _, row in results_df.iterrows():
        target = SYNTHETIC_SOTA_TARGETS.get(row["dataset"])
        if target is None:
            continue
        spec = SYNTHETIC_BENCHMARK_SPECS[row["dataset"]]
        comparable = (
            str(row["dataset_sha256"]) == spec["sha256"]
            and row["protocol"] == "full_stream_test_then_train"
            and int(row["n_samples"]) == 50000
            and int(row["preq_eval_samples"]) == 50000
            and int(row["batch_train_samples"]) == 0
            and int(row["n_features"]) == spec["n_features"]
            and int(row["n_labels"]) == spec["n_labels"]
        )
        if not comparable:
            print(
                f"{row['dataset']:<11} {row['adwin_arm']:<4} "
                "not comparable (stream hash/schema/protocol mismatch)"
            )
            continue
        margins = {
            "macro_f1": float(row["macro_f1"]) - target["macro_f1"],
            "micro_f1": float(row["micro_f1"]) - target["micro_f1"],
            "hamming_loss": (
                target["hamming_loss"] - float(row["hamming_loss"])
            ),
            "subset_accuracy": (
                float(row["subset_accuracy"])
                - target["subset_accuracy"]
            ),
        }
        wins = sum(
            value > SOTA_ROUNDING_TOLERANCE
            for value in margins.values()
        )
        ties = sum(
            abs(value) <= SOTA_ROUNDING_TOLERANCE
            for value in margins.values()
        )
        print(
            f"{row['dataset']:<11} {row['adwin_arm']:<4} "
            f"{margins['macro_f1']:>+11.6f} "
            f"{margins['micro_f1']:>+11.6f} "
            f"{margins['hamming_loss']:>+11.6f} "
            f"{margins['subset_accuracy']:>+11.6f} {wins:>3}/{ties:<3}"
        )
    print("-" * 75)


def main(argv=None):
    args = parse_args(argv)
    print("=" * 60)
    print("No-Feature-Clusters ML-DynED")
    print("Prequential Evaluation on Five Synthetic Datasets")
    print("=" * 60)
    print("Source: %s" % PROJECT_DIR)
    print("ADWIN adapter: %s" % ADWIN_IMPLEMENTATION_VERSION)
    print("ADWIN source: %s" % ADWIN_SOURCE_PATH)

    arff_files = discover_synthetic_arffs(
        args.datasets_path, requested=args.dataset
    )
    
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

    if any(config.enable_adwin for _arm, config in arms):
        print("ADWIN backend: %s" % ADWIN_IMPLEMENTATION_VERSION)
    else:
        print("ADWIN backend: disabled")
    print(
        "Arms: %s" % ", ".join("ADWIN-" + arm for arm, _config in arms)
    )
    
    output_file = _synthetic_output_filename()
    
    results = []
    for filepath in arff_files:
        dataset_name = _canonical_synthetic_stem(filepath)
        for arm, config in arms:
            print("\nArm: ADWIN-%s" % arm)
            result = run_experiment(
                filepath,
                dataset_name,
                batch_train_ratio=batch_train_ratio,
                config=config,
            )
            _save_results(results + [result], output_file)
            results.append(result)
            print(f"   [Saved to {output_file}]")

    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    _print_summary(results_df)
    _print_adwin_comparison(results_df)
    _print_sota_comparison(results_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
