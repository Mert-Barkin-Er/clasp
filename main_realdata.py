import csv
import io
import re
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from DynED import MLDynED, TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
import os
from datetime import datetime
from tqdm import tqdm
import traceback

try:
    import arff as liac_arff  # For sparse ARFF support
except ModuleNotFoundError:
    liac_arff = None


PARALLEL_DATASET_WORKERS = max(1, min(
    int(os.getenv("MLDYNED_DATASET_WORKERS", "1")),
    os.cpu_count() or 1,
))


def safe_divide(numer, denom):
    numer = np.asarray(numer, dtype=float)
    denom = np.asarray(denom, dtype=float)
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom != 0)


def parse_attribute_line(line):
    match = re.match(r"@attribute\s+('.*?'|\".*?\"|\S+)\s+(.+)", line, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Could not parse ARFF attribute line: {line}")

    name = match.group(1).strip().strip("'\"")
    atype = match.group(2).strip()
    if atype.startswith('{') and atype.endswith('}'):
        return name, [v.strip().strip("'\"") for v in atype[1:-1].split(',')]
    return name, atype.lower()


def parse_arff_value(value):
    value = str(value).strip().strip("'\"")
    return 0 if value in {'', '?'} else value


def relation_label_count(relation, n_attrs):
    relation = str(relation or '').strip().strip("'\"")

    reorder_match = re.search(
        r"Reorder-R(\d+)-(\d+),1-(\d+)",
        relation,
        flags=re.IGNORECASE
    )
    if reorder_match is not None:
        start, end, _ = (int(v) for v in reorder_match.groups())
        label_count = end - start + 1
        if 0 < label_count < n_attrs:
            return label_count

    class_count_match = re.search(
        r"(?:^|[\s:])-C\s+(-?\d+)(?:\D|$)",
        relation,
        flags=re.IGNORECASE
    )
    if class_count_match is not None:
        label_count = abs(int(class_count_match.group(1)))
        if 0 < label_count < n_attrs:
            return label_count

    return None


def is_label_name(name):
    return re.match(r"^(class|label)[-_]?\d", str(name), re.IGNORECASE) is not None


def split_all_binary_columns(attr_names, relation):
    label_count = relation_label_count(relation, len(attr_names))
    if label_count is not None:
        return attr_names[label_count:], attr_names[:label_count]

    label_cols = [name for name in attr_names if is_label_name(name)]
    if 0 < len(label_cols) < len(attr_names):
        label_set = set(label_cols)
        feature_cols = [name for name in attr_names if name not in label_set]
        return feature_cols, label_cols

    feature_cols = [
        name for name in attr_names
        if re.match(r'^Cluster\d+$', name, re.IGNORECASE)
    ]
    if feature_cols:
        feature_set = set(feature_cols)
        label_cols = [name for name in attr_names if name not in feature_set]
        return feature_cols, label_cols

    return [], list(attr_names)


def load_arff_without_liac(filepath):
    relation = ''
    attr_names = []
    attr_types = []
    rows = []
    in_data = False

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith('%'):
                continue

            lower = line.lower()
            if not in_data:
                if lower.startswith('@relation'):
                    relation = line.split(None, 1)[1].strip() if len(line.split(None, 1)) > 1 else ''
                elif lower.startswith('@attribute'):
                    name, atype = parse_attribute_line(line)
                    attr_names.append(name)
                    attr_types.append(atype)
                elif lower.startswith('@data'):
                    in_data = True
                continue

            if line.startswith('{') and line.endswith('}'):
                dense_row = [0] * len(attr_names)
                sparse_items = line[1:-1].strip()
                if sparse_items:
                    for item in sparse_items.split(','):
                        idx_text, _, value = item.strip().partition(' ')
                        if idx_text:
                            dense_row[int(idx_text)] = parse_arff_value(value)
                rows.append(dense_row)
            else:
                row = next(csv.reader([line], skipinitialspace=True))
                rows.append([parse_arff_value(v) for v in row])

    return pd.DataFrame(rows, columns=attr_names), attr_names, attr_types, relation


def load_single_arff(filepath):
    """Compatibility loader using the same strict schema as the stream path."""
    schema = inspect_arff_schema(filepath)
    rows = list(iter_arff_rows(filepath, schema))
    if rows:
        X = np.stack([features for features, _ in rows])
        Y = np.stack([labels for _, labels in rows])
    else:
        X = np.empty((0, schema.n_features), dtype=np.float64)
        Y = np.empty((0, schema.n_labels), dtype=np.int8)
    return X, Y, list(schema.feature_names), list(schema.label_names)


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
    return (
        "no-feature-clusters_%s_logistic-activation-threshold-%g-margin-%d_"
        "gamma-%g_%s_activator-lr%g-l2%g-%s_stage2-%s"
    ) % (
        partition,
        config.gate_threshold,
        config.gate_margin,
        config.stage_coupling_gamma,
        decision,
        config.activation_learning_rate,
        config.activation_l2,
        activation_mode,
        stage2_mode,
    )


def run_experiment_realdata(
    arff_path,
    dataset_name,
    show_progress=True,
    model_kind="two-stage",
    config=None,
    injected_drift_sample=None,
):
    """Run full-stream test-then-train evaluation with bounded memory."""
    print("\n%s" % ("=" * 60))
    print("Dataset: %s" % dataset_name)
    print("%s" % ("=" * 60))

    schema = inspect_arff_schema(arff_path)
    n_labels = schema.n_labels
    n_features = schema.n_features
    if model_kind not in {"two-stage", "legacy"}:
        raise ValueError("model_kind must be 'two-stage' or 'legacy'")
    if injected_drift_sample is not None:
        numeric_drift_sample = float(injected_drift_sample)
        if (not np.isfinite(numeric_drift_sample) or
                not numeric_drift_sample.is_integer() or
                numeric_drift_sample < 1):
            raise ValueError(
                "injected_drift_sample must be a positive integer or None"
            )
        injected_drift_sample = int(numeric_drift_sample)
    if config is None:
        config = TwoStageConfig()
    elif isinstance(config, dict):
        config = TwoStageConfig(**config)

    np.random.seed(42)
    if model_kind == "two-stage":
        model = TwoStageMLDynED(
            n_labels=n_labels, config=config, random_state=42
        )
        if injected_drift_sample is not None:
            model.watch_trigger_fires_from(injected_drift_sample)
        model_name = "TwoStageMLDynED"
        variant = experiment_variant(model.config)
    else:
        model = MLDynED(n_labels=n_labels)
        model_name = "MLDynED"
        variant = "legacy-flat-ensemble"

    print("   Protocol: full-stream test-then-train")
    print("   Features: %d, Labels: %d" % (n_features, n_labels))
    metric_tracker = PrequentialMultilabelMetrics(n_labels)
    rows = iter_arff_rows(arff_path, schema)
    rows = tqdm(
        rows,
        desc="   Test-then-train",
        disable=not show_progress,
    )
    for x, y_true in rows:
        if model_kind == "two-stage":
            trace = model.predict_detailed(x)
            y_pred = trace.prediction
            scores = trace.combined_scores
            metric_tracker.update(y_true, y_pred, scores)
            model.learn_one(
                x, y_true, y_pred=y_pred, prediction_trace=trace
            )
        else:
            y_pred = np.asarray(model.predict(x), dtype=np.int8)
            scores = model.last_prediction_scores.copy()
            metric_tracker.update(y_true, y_pred, scores)
            model.learn_one(x, y_true, y_pred=y_pred)

    metrics = metric_tracker.compute()
    n_total = metrics.pop("n_samples")
    print("   Processed samples: %d" % n_total)
    print(
        "   Subset Acc: %.2f%%, Hamming Score: %.4f, Ex-F1: %.4f, "
        "Micro-F1: %.4f, AP: %.4f, Rank Loss: %.4f"
        % (
            metrics["subset_accuracy"] * 100.0,
            metrics["hamming_score"],
            metrics["example_f1"],
            metrics["micro_f1"],
            metrics["average_precision"],
            metrics["ranking_loss"],
        )
    )

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "protocol": "full_stream_test_then_train",
        "n_train": 0,
        "n_test": n_total,
        "n_stream": n_total,
        "n_features": n_features,
        "n_labels": n_labels,
    }
    result.update(metrics)
    if model_kind == "two-stage":
        diagnostics = model.diagnostics()
        error = diagnostics["error_decomposition"]
        compute = diagnostics["compute"]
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
            "final_gamma": model.config.stage_coupling_gamma,
            "activation_threshold": model.config.gate_threshold,
            "activation_margin": model.config.gate_margin,
            "activation_learning_rate": (
                model.config.activation_learning_rate
            ),
            "activation_l2": model.config.activation_l2,
            "activation_preprocessing": (
                model.config.activation_preprocessing
            ),
            "activation_scaler_decay": (
                model.config.activation_scaler_decay
            ),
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
        })
        result.update(compact_model_diagnostics(
            model, injected_drift_sample=injected_drift_sample
        ))
    else:
        result.update({
            "legacy_drift_count": int(model.drift_count),
            "final_lambda": float(model.lambda_param),
        })
    return result


def run_experiment_worker(
    arff_path, dataset_name, model_kind="two-stage", config=None,
    injected_drift_sample=None,
):
    log = io.StringIO()
    with redirect_stdout(log):
        result = run_experiment_realdata(
            arff_path,
            dataset_name,
            show_progress=False,
            model_kind=model_kind,
            config=config,
            injected_drift_sample=injected_drift_sample,
        )
    return result, log.getvalue()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Prequential evaluation for no-feature-clusters ML-DynED "
            "and its baseline."
        )
    )
    parser.add_argument("--datasets-path", default="datasets")
    parser.add_argument(
        "--dataset", action="append", default=None,
        help="Run only this dataset filename or stem; repeat for several.",
    )
    parser.add_argument(
        "--model", choices=("two-stage", "legacy"), default="two-stage"
    )
    parser.add_argument(
        "--activation-learning-rate", type=float, default=0.05,
        help="Learning rate for each label-cluster activation model.",
    )
    parser.add_argument(
        "--activation-l2", type=float, default=0.0,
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
    parser.add_argument("--activation-threshold", type=float, default=0.05)
    parser.add_argument("--activation-margin", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=1.0)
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
    parser.add_argument("--disable-global-trigger", action="store_true")
    parser.add_argument("--disable-cohesion-trigger", action="store_true")
    parser.add_argument("--forced-recluster-interval", type=int, default=None)
    parser.add_argument(
        "--injected-drift-sample", type=int, default=None,
        help="Optional known drift index for trigger time-to-fire reporting.",
    )
    parser.add_argument(
        "--workers", type=int, default=PARALLEL_DATASET_WORKERS,
        help="Dataset workers; defaults to one for bounded memory.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print("=" * 60)
    print(
        "No-Feature-Clusters ML-DynED"
        if args.model == "two-stage" else "Legacy ML-DynED"
    )
    print("Prequential Evaluation on Real Datasets")
    print("=" * 60)

    datasets_path = args.datasets_path
    if not os.path.isdir(datasets_path):
        print("Dataset directory not found: %s" % datasets_path)
        return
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
        print("\nNo matching ARFF datasets found.")
        return

    config = TwoStageConfig(
        activation_learning_rate=args.activation_learning_rate,
        activation_l2=args.activation_l2,
        activation_preprocessing=(
            args.activation_preprocessing.replace("-", "_")
        ),
        activation_scaler_decay=args.activation_scaler_decay,
        activation_scaler_floor=args.activation_scaler_floor,
        activation_scaler_clip=args.activation_scaler_clip,
        gate_threshold=args.activation_threshold,
        gate_margin=args.activation_margin,
        stage_coupling_gamma=args.gamma,
        stage2_preprocessing=args.stage2_preprocessing.replace("-", "_"),
        stage2_scaler_decay=args.stage2_scaler_decay,
        stage2_scaler_floor=args.stage2_scaler_floor,
        stage2_scaler_clip=args.stage2_scaler_clip,
        decision_mode=args.decision.replace("-", "_"),
        top_h_initial_cardinality=args.top_h_initial_cardinality,
        partition_mode=args.partition_mode,
        random_label_clusters=args.random_label_clusters,
        enable_global_trigger=not args.disable_global_trigger,
        enable_cohesion_trigger=not args.disable_cohesion_trigger,
        forced_recluster_interval=args.forced_recluster_interval,
        random_state=42,
    )
    if args.model == "two-stage":
        print("\nVariant: %s" % experiment_variant(config))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    prefix = "twostage" if args.model == "two-stage" else "legacy"
    output_file = f'results_{prefix}_realdata_{timestamp}.csv'
    
    results = []
    dataset_order = {f.replace('.arff', ''): i for i, f in enumerate(arff_files)}

    def save_results():
        ordered = sorted(results, key=lambda r: dataset_order.get(r['dataset'], len(dataset_order)))
        pd.DataFrame(ordered).to_csv(output_file, index=False)
        print(f"   [Saved to {output_file}]")
        return ordered

    if args.workers <= 1 or len(arff_files) <= 1:
        for arff_file in arff_files:
            arff_path = os.path.join(datasets_path, arff_file)
            dataset_name = arff_file.replace('.arff', '')
            try:
                results.append(run_experiment_realdata(
                    arff_path,
                    dataset_name,
                    model_kind=args.model,
                    config=config,
                    injected_drift_sample=args.injected_drift_sample,
                ))
                save_results()
            except Exception as e:
                print(f"   ERROR: {e}")
                traceback.print_exc()
                continue
    else:
        worker_count = min(max(1, args.workers), len(arff_files))
        print(f"\nRunning up to {worker_count} datasets at the same time")
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    run_experiment_worker,
                    os.path.join(datasets_path, arff_file),
                    arff_file.replace('.arff', ''),
                    args.model,
                    config,
                    args.injected_drift_sample,
                ): arff_file
                for arff_file in arff_files
            }

            for future in as_completed(futures):
                arff_file = futures[future]
                try:
                    result, log = future.result()
                    if log.strip():
                        print(log.rstrip())
                    results.append(result)
                    print(f"   Finished {arff_file}")
                    save_results()
                except Exception as e:
                    print(f"   ERROR in {arff_file}: {e}")
                    traceback.print_exc()
                    continue
    
    if not results:
        print(f"\nNo successful dataset runs. No results were written to {output_file}")
        return

    results_df = pd.DataFrame(
        sorted(results, key=lambda r: dataset_order.get(r['dataset'], len(dataset_order)))
    )
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    print("\n" + "=" * 140)
    print("SUMMARY OF RESULTS")
    print("=" * 140)
    print(f"{'Dataset':<15} {'S.Acc':>8} {'H.Sco':>8} {'Ex.Acc':>8} {'Ex.Pre':>8} {'Ex.Rec':>8} {'Ex.F1':>8} {'Mi.F1':>8} {'Ma.F1':>8}")
    print("-" * 140)
    for _, row in results_df.iterrows():
        print(f"{row['dataset']:<15} {row['subset_accuracy']:>8.4f} {row['hamming_score']:>8.4f} "
              f"{row['example_accuracy']:>8.4f} {row['example_precision']:>8.4f} "
              f"{row['example_recall']:>8.4f} {row['example_f1']:>8.4f} "
              f"{row['micro_f1']:>8.4f} {row['macro_f1']:>8.4f}")
    print("-" * 140)
    
    print(f"{'AVERAGE':<15} {results_df['subset_accuracy'].mean():>8.4f} {results_df['hamming_score'].mean():>8.4f} "
          f"{results_df['example_accuracy'].mean():>8.4f} {results_df['example_precision'].mean():>8.4f} "
          f"{results_df['example_recall'].mean():>8.4f} {results_df['example_f1'].mean():>8.4f} "
          f"{results_df['micro_f1'].mean():>8.4f} {results_df['macro_f1'].mean():>8.4f}")
    print("=" * 140)


if __name__ == "__main__":
    main()
