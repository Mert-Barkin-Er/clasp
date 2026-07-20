import numpy as np
import pandas as pd
from DynED import TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema, iter_arff_rows
from dyned_evaluation import PrequentialMultilabelMetrics
from dyned_experiment_diagnostics import compact_model_diagnostics
from main_realdata import experiment_variant, resolve_feature_mode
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
    feature_mode="auto",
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
    config, resolved_feature_mode = resolve_feature_mode(
        config, schema, feature_mode
    )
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
        model.learn_one(
            x, y_true, y_pred=y_pred, prediction_trace=trace
        )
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

    print(f"   Exact Match: {metric_values['exact_match_accuracy']*100:.2f}%, "
          f"Hamming Loss: {metric_values['hamming_loss']:.4f}, "
          f"Micro-F1: {metric_values['micro_f1']:.4f}, "
          f"AP: {metric_values['average_precision']:.4f}, "
          f"Rank Loss: {metric_values['ranking_loss']:.4f}, "
          f"Drifts: {model.drift_count}")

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
        'feature_mode': resolved_feature_mode,
        'feature_decay': model.config.feature_decay,
        'feature_scaler_decay': model.config.feature_scaler_decay,
        'stage2_preprocessing': model.config.stage2_preprocessing,
        'stage2_scaler_decay': model.config.stage2_scaler_decay,
        'stage2_scaler_clip': model.config.stage2_scaler_clip,
        'stage2_scaler_floor': model.config.stage2_scaler_floor,
        'stage1_label_miss_rate': error_diagnostics['stage1_label_miss_rate'],
        'stage2_label_miss_rate': error_diagnostics['stage2_label_miss_rate'],
        'final_gamma': model.config.stage_coupling_gamma,
        'decision_mode': model.config.decision_mode,
        'final_top_h': diagnostics['decision']['top_h']['h'],
    }
    result.update(metric_values)
    result.update(compact_model_diagnostics(model))
    return result


def main():
    print("=" * 60)
    print("Two-Stage ML-DynED")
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
    print(f"{'Dataset':<15} {'Exact Match':>12} {'Hamming Loss':>13} {'Micro-F1':>10} {'Macro-F1':>10} {'Drifts':>8}")
    print("-" * 100)
    for _, row in results_df.iterrows():
        print(f"{row['dataset']:<15} {row['exact_match_accuracy']*100:>11.2f}% {row['hamming_loss']:>13.4f} "
              f"{row['micro_f1']:>10.4f} {row['macro_f1']:>10.4f} "
              f"{row['structural_drift_count']:>8}")
    print("-" * 100)
    
    print(f"{'AVERAGE':<15} {results_df['exact_match_accuracy'].mean()*100:>11.2f}% "
          f"{results_df['hamming_loss'].mean():>13.4f} "
          f"{results_df['micro_f1'].mean():>10.4f} {results_df['macro_f1'].mean():>10.4f} "
          f"{results_df['structural_drift_count'].mean():>8.1f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
