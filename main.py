import numpy as np
import pandas as pd
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
from main_realdata import experiment_variant
import os
import glob
from datetime import datetime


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
        config = TwoStageConfig(random_state=42)
    elif isinstance(config, dict):
        config = TwoStageConfig(**config)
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

    print(f"   Exact Match: {metric_values['exact_match_accuracy']*100:.2f}%, "
          f"Hamming Loss: {metric_values['hamming_loss']:.4f}, "
          f"Micro-F1: {metric_values['micro_f1']:.4f}, "
          f"AP: {metric_values['average_precision']:.4f}, "
          f"Rank Loss: {metric_values['ranking_loss']:.4f}, "
          f"Structural Drifts: {model.drift_count}, "
          f"ADWIN Drifts: {model.adwin_drift_count}")

    result = {
        'dataset': dataset_name,
        'model': 'TwoStageMLDynED',
        'variant': experiment_variant(model.config),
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


def main():
    print("=" * 60)
    print("No-Feature-Clusters ML-DynED")
    print("Prequential Evaluation on All Synthetic Datasets")
    print("=" * 60)

    data_candidates = ['dataset/synthdata', 'datasets']
    synthdata_path = next(
        (path for path in data_candidates if glob.glob(os.path.join(path, '*.arff'))),
        data_candidates[0]
    )
    arff_files = glob.glob(os.path.join(synthdata_path, '*.arff'))
    
    arff_files = [f for f in arff_files if not f.endswith(':Zone.Identifier')]
    arff_files.sort()
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {os.path.basename(f)}")

    if not arff_files:
        print("\nNo ARFF datasets found in dataset/synthdata or datasets.")
        return

    batch_train_ratio = 0.0
    print("\nProtocol: full-stream test-then-train evaluation")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'results_twostage_synthdata_{timestamp}.csv'
    
    results = []
    for filepath in arff_files:
        dataset_name = os.path.basename(filepath).replace('.arff', '')
        try:
            result = run_experiment(filepath, dataset_name, batch_train_ratio=batch_train_ratio)
            results.append(result)
            
            results_df = pd.DataFrame(results)
            results_df.to_csv(output_file, index=False)
            print(f"   [Saved to {output_file}]")
        except Exception as e:
            print(f"   ERROR: {e}")
            continue
    
    if not results:
        print(f"\nNo successful dataset runs. No results were written to {output_file}")
        return

    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    print("\n" + "=" * 100)
    print("SUMMARY OF RESULTS")
    print("=" * 100)
    print(
        f"{'Dataset':<15} {'Exact Match':>12} {'Hamming Loss':>13} "
        f"{'Micro-F1':>10} {'Macro-F1':>10} {'Struct':>8} {'ADWIN':>8}"
    )
    print("-" * 100)
    for _, row in results_df.iterrows():
        print(f"{row['dataset']:<15} {row['exact_match_accuracy']*100:>11.2f}% {row['hamming_loss']:>13.4f} "
              f"{row['micro_f1']:>10.4f} {row['macro_f1']:>10.4f} "
              f"{row['structural_drift_count']:>8} "
              f"{row['adwin_drift_count']:>8}")
    print("-" * 100)
    
    print(f"{'AVERAGE':<15} {results_df['exact_match_accuracy'].mean()*100:>11.2f}% "
          f"{results_df['hamming_loss'].mean():>13.4f} "
          f"{results_df['micro_f1'].mean():>10.4f} {results_df['macro_f1'].mean():>10.4f} "
          f"{results_df['structural_drift_count'].mean():>8.1f} "
          f"{results_df['adwin_drift_count'].mean():>8.1f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
