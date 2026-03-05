"""
Run ML-DynED on all synthetic multi-label datasets with prequential evaluation.
Results are saved to a CSV file.
"""
import numpy as np
from scipy.io import arff
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from DynED import MLDynED
import os
import glob
from datetime import datetime


def load_synthetic_arff(filepath):
    """
    Load synthetic multi-label ARFF file.
    Labels are at the beginning (class0-class7), features follow.
    Supports both 'att' naming (SynHP/SynRBF) and 'nominal/numeric' naming (SynTree).
    """
    data, meta = arff.loadarff(filepath)
    df = pd.DataFrame(data)
    
    # Convert bytes to proper types
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
    
    # For synthetic data: labels are columns starting with 'class'
    # Features can start with 'att', 'nominal', or 'numeric' depending on dataset
    label_cols = [col for col in df.columns if col.startswith('class')]
    feature_cols = [col for col in df.columns if col.startswith(('att', 'nominal', 'numeric'))]
    
    # Encode categorical (nominal) features using label encoding
    for col in feature_cols:
        if df[col].dtype == object:
            df[col] = pd.Categorical(df[col]).codes
        else:
            # Try to convert to numeric
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    X = df[feature_cols].values.astype(float).tolist()
    Y = df[label_cols].values.astype(int).tolist()
    
    return X, Y, feature_cols, label_cols


def run_experiment(filepath, dataset_name, batch_train_ratio=0.0):
    """
    Run prequential evaluation on a single dataset.
    
    Args:
        filepath: Path to the ARFF file
        dataset_name: Name of the dataset
        batch_train_ratio: Fraction of data to use for initial batch training (0.0 to 1.0)
    
    Returns a dictionary of results.
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Load data
    X_all, Y_all, feature_names, label_names = load_synthetic_arff(filepath)
    
    n_labels = len(label_names)
    n_features = len(feature_names)
    n_samples = len(X_all)
    
    print(f"   Samples: {n_samples}, Features: {n_features}, Labels: {n_labels}")
    
    # Warm-up scaling
    warmup_size = 500
    scaler = StandardScaler()
    scaler.fit(X_all[:warmup_size])
    X_scaled = scaler.transform(X_all).tolist()
    
    # Initialize model
    np.random.seed(42)
    model = MLDynED(
        n_labels=n_labels,
        pool_size=50,
        active_size=10,
        lambda_init=0.5,
        lambda_delta=0.1,
        window_size=500
    )
    
    # Batch training on initial portion
    batch_size = int(n_samples * batch_train_ratio)
    if batch_size > 0:
        print(f"   Batch training on {batch_size} samples ({batch_train_ratio*100:.0f}%)...")
        X_batch = X_scaled[:batch_size]
        Y_batch = Y_all[:batch_size]
        model.fit(X_batch, Y_batch)
        print(f"   Batch training complete.")
    
    # Prequential evaluation on remaining data
    X_preq = X_scaled[batch_size:]
    Y_preq = Y_all[batch_size:]
    n_preq = len(X_preq)
    
    print(f"   Prequential evaluation on {n_preq} samples...")
    
    all_y_true = []
    all_y_pred = []
    correct = 0
    drift_count = 0
    prev_lambda = model.lambda_param
    
    for i, (x, y_true) in enumerate(zip(X_preq, Y_preq)):
        # Predict first
        y_pred = model.predict(x)
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)
        if y_pred == y_true:
            correct += 1
        
        # Then update
        model.learn_one(x, y_true, y_pred=y_pred)
        
        # Track drift
        if model.lambda_param < prev_lambda:
            drift_count += 1
        prev_lambda = model.lambda_param
        
        # Progress
        if (i + 1) % 10000 == 0:
            print(f"   Progress: {i+1}/{n_preq} ({100*(i+1)/n_preq:.0f}%)")
    
    # Calculate metrics
    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)
    
    # Hamming Loss
    hamming_loss = np.mean(y_true_arr != y_pred_arr)
    
    # Exact Match Accuracy
    exact_match = correct / n_preq if n_preq > 0 else 0.0
    
    # Micro metrics
    micro_precision = precision_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    
    # Macro metrics
    macro_precision = precision_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    macro_recall = recall_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    
    print(f"   Exact Match: {exact_match*100:.2f}%, Hamming Loss: {hamming_loss:.4f}, "
          f"Micro-F1: {micro_f1:.4f}, Drifts: {drift_count}")
    
    return {
        'dataset': dataset_name,
        'n_samples': n_samples,
        'batch_train_samples': batch_size,
        'preq_eval_samples': n_preq,
        'n_features': n_features,
        'n_labels': n_labels,
        'exact_match_accuracy': exact_match,
        'hamming_loss': hamming_loss,
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'drift_count': drift_count,
        'final_lambda': model.lambda_param
    }


def main():
    print("=" * 60)
    print("ML-DynED: Multi-Label Dynamic Ensemble Diversity")
    print("Prequential Evaluation on All Synthetic Datasets")
    print("=" * 60)
    
    # Find all .arff files in synthdata folder
    synthdata_path = 'dataset/synthdata'
    arff_files = glob.glob(os.path.join(synthdata_path, '*.arff'))
    
    # Filter out Zone.Identifier files (Windows metadata)
    arff_files = [f for f in arff_files if not f.endswith(':Zone.Identifier')]
    arff_files.sort()
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {os.path.basename(f)}")
    
    # Batch training ratio (0.0 = pure prequential, 0.1 = 10% batch training first)
    batch_train_ratio = 0.2  # Change this value as needed
    print(f"\nBatch training ratio: {batch_train_ratio*100:.0f}%")
    
    # Create output file with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'results_synthdata_{timestamp}.csv'
    
    # Run experiments and save after each dataset
    results = []
    for filepath in arff_files:
        dataset_name = os.path.basename(filepath).replace('.arff', '')
        try:
            result = run_experiment(filepath, dataset_name, batch_train_ratio=batch_train_ratio)
            results.append(result)
            
            # Save incrementally after each dataset
            results_df = pd.DataFrame(results)
            results_df.to_csv(output_file, index=False)
            print(f"   [Saved to {output_file}]")
        except Exception as e:
            print(f"   ERROR: {e}")
            continue
    
    # Final DataFrame
    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    # Print summary table
    print("\n" + "=" * 100)
    print("SUMMARY OF RESULTS")
    print("=" * 100)
    print(f"{'Dataset':<15} {'Exact Match':>12} {'Hamming Loss':>13} {'Micro-F1':>10} {'Macro-F1':>10} {'Drifts':>8}")
    print("-" * 100)
    for _, row in results_df.iterrows():
        print(f"{row['dataset']:<15} {row['exact_match_accuracy']*100:>11.2f}% {row['hamming_loss']:>13.4f} "
              f"{row['micro_f1']:>10.4f} {row['macro_f1']:>10.4f} {row['drift_count']:>8}")
    print("-" * 100)
    
    # Averages
    print(f"{'AVERAGE':<15} {results_df['exact_match_accuracy'].mean()*100:>11.2f}% "
          f"{results_df['hamming_loss'].mean():>13.4f} "
          f"{results_df['micro_f1'].mean():>10.4f} {results_df['macro_f1'].mean():>10.4f} "
          f"{results_df['drift_count'].mean():>8.1f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
