"""
Run ML-DynED on all real multi-label datasets with prequential evaluation.
Loads single ARFF files and splits into train/test (70/30).
Results are saved to a CSV file.
"""
import re
import numpy as np
from scipy.io import arff as scipy_arff
import arff as liac_arff  # For sparse ARFF support
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from DynED import MLDynED
import os
from datetime import datetime
from tqdm import tqdm


def load_single_arff(filepath):
    """
    Load a single multi-label ARFF file.
    Auto-detects labels as {0,1} nominal attributes.
    
    Args:
        filepath: Path to ARFF file
        
    Returns:
        X, Y, feature_names, label_names
    """
    # Try liac-arff first (better attribute type detection)
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        arff_data = liac_arff.load(f)
    
    attr_names = []
    attr_types = []
    for attr in arff_data['attributes']:
        attr_names.append(attr[0])
        attr_types.append(attr[1])
    
    n_attrs = len(attr_names)
    
    # Convert data to dense format
    rows = []
    for row in arff_data['data']:
        if isinstance(row, dict):
            # Sparse format: {index: value, ...}
            dense_row = [0.0] * n_attrs
            for idx, val in row.items():
                dense_row[idx] = val
            rows.append(dense_row)
        else: 
            rows.append(list(row))
    
    df = pd.DataFrame(rows, columns=attr_names)
    
    # Detect labels: {0,1} or {'0','1'} nominal attributes
    label_cols = []
    feature_cols = []
    
    # First pass: identify binary attributes
    binary_cols = []
    non_binary_cols = []
    
    for i, (name, atype) in enumerate(zip(attr_names, attr_types)):
        is_binary = False
        if isinstance(atype, (list, tuple)):
            # Check if it's a binary {0,1} attribute
            atype_set = set(str(v) for v in atype)
            if atype_set == {'0', '1'} or atype_set == {0, 1}:
                is_binary = True
        
        if is_binary:
            binary_cols.append(name)
        else:
            non_binary_cols.append(name)
    
    # If ALL attributes are binary (e.g., Corel datasets), use naming heuristics
    # Features typically have names like "Cluster0", "Cluster1", etc.
    if len(non_binary_cols) == 0:
        for name in attr_names:
            # Features: Cluster0, Cluster1, ..., or similar numeric patterns
            if re.match(r'^Cluster\d+$', name, re.IGNORECASE):
                feature_cols.append(name)
            else:
                label_cols.append(name)
    else:
        # Standard case: binary = labels, non-binary = features
        label_cols = binary_cols
        feature_cols = non_binary_cols
    
    if not label_cols:
        raise ValueError(f"No label columns detected in {filepath}")
    
    if not feature_cols:
        raise ValueError(f"No feature columns detected in {filepath}. "
                        f"Total attributes: {n_attrs}, Binary attributes: {len(binary_cols)}")
    
    # Convert features to numeric
    for col in feature_cols:
        if df[col].dtype == object:
            # Try numeric first, then categorical encoding
            try:
                df[col] = pd.to_numeric(df[col], errors='raise')
            except:
                df[col] = pd.Categorical(df[col]).codes.astype(float)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # Convert labels to integer
    for col in label_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    X = df[feature_cols].values.astype(float)
    Y = df[label_cols].values.astype(int)
    
    return X, Y, feature_cols, label_cols


def run_experiment_realdata(arff_path, dataset_name):
    """
    Run prequential evaluation on a real dataset.
    
    Args:
        arff_path: Path to the single ARFF file
        dataset_name: Name of the dataset
    
    Returns a dictionary of results.
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Load single ARFF file
    X, Y, feature_names, label_names = load_single_arff(arff_path)
    
    n_total = len(X)
    n_labels = len(label_names)
    n_features = len(feature_names)
    
    # Split into train/test (70/30)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=42, shuffle=False
    )
    
    n_train = len(X_train)
    n_test = len(X_test)
    
    print(f"   Total samples: {n_total}, Train: {n_train}, Test: {n_test}")
    print(f"   Features: {n_features}, Labels: {n_labels}")
    
    # Scale features using training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).tolist()
    X_test_scaled = scaler.transform(X_test).tolist()
    Y_train = Y_train.tolist()
    Y_test = Y_test.tolist()
    
    # Initialize model
    np.random.seed(42)
    model = MLDynED(
        n_labels=n_labels,
        pool_size=20,
        active_size=5,
        lambda_init=0.5,
        lambda_delta=0.1,
        window_size=min(500, n_train // 2)  # Adapt window size to dataset size
    )
    
    # Warmup training (500 samples only)
    warmup_size = min(500, len(X_train_scaled))
    model.fit(X_train_scaled[:warmup_size], Y_train[:warmup_size])
    
    # Continue learning on remaining training samples (no metrics collected)
    remaining_train = list(zip(X_train_scaled[warmup_size:], Y_train[warmup_size:]))
    if len(remaining_train) > 0:
        for x, y_true in tqdm(remaining_train, desc="   Learning (train)"):
            y_pred = model.predict(x)
            model.learn_one(x, y_true, y_pred=y_pred)
    
    # Prequential evaluation on test set (collect metrics)
    all_y_true = []
    all_y_pred = []
    correct = 0
    drift_count = 0
    prev_lambda = model.lambda_param
    
    for x, y_true in tqdm(zip(X_test_scaled, Y_test), total=n_test, desc="   Evaluating (test)"):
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
    
    # Calculate metrics
    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)
    
    # Hamming Loss and Hamming Score
    hamming_loss = np.mean(y_true_arr != y_pred_arr)
    hamming_score = 1 - hamming_loss
    
    # Subset Accuracy (Exact Match)
    exact_match = correct / n_test if n_test > 0 else 0.0
    subset_accuracy = exact_match
    
    # Example-based metrics (per-sample, then averaged)
    n_samples = len(y_true_arr)
    ex_accuracies = []
    ex_precisions = []
    ex_recalls = []
    ex_f1s = []
    
    for i in range(n_samples):
        y_t = y_true_arr[i]
        y_p = y_pred_arr[i]
        
        tp = np.sum((y_t == 1) & (y_p == 1))
        fp = np.sum((y_t == 0) & (y_p == 1))
        fn = np.sum((y_t == 1) & (y_p == 0))
        tn = np.sum((y_t == 0) & (y_p == 0))
        
        # Example Accuracy: (TP + TN) / total labels
        ex_acc = (tp + tn) / len(y_t) if len(y_t) > 0 else 0
        ex_accuracies.append(ex_acc)
        
        # Example Precision: TP / (TP + FP)
        ex_prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        ex_precisions.append(ex_prec)
        
        # Example Recall: TP / (TP + FN)
        ex_rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        ex_recalls.append(ex_rec)
        
        # Example F1: 2 * P * R / (P + R)
        ex_f1 = 2 * ex_prec * ex_rec / (ex_prec + ex_rec) if (ex_prec + ex_rec) > 0 else 0
        ex_f1s.append(ex_f1)
    
    example_accuracy = np.mean(ex_accuracies)
    example_precision = np.mean(ex_precisions)
    example_recall = np.mean(ex_recalls)
    example_f1 = np.mean(ex_f1s)
    
    # Micro metrics
    micro_precision = precision_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    
    # Macro metrics
    macro_precision = precision_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    macro_recall = recall_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
    
    print(f"   Subset Acc: {subset_accuracy*100:.2f}%, Hamming Score: {hamming_score:.4f}, "
          f"Ex-F1: {example_f1:.4f}, Micro-F1: {micro_f1:.4f}, Drifts: {drift_count}")
    
    return {
        'dataset': dataset_name,
        'n_train': n_train,
        'n_test': n_test,
        'n_features': n_features,
        'n_labels': n_labels,
        'subset_accuracy': subset_accuracy,
        'hamming_score': hamming_score,
        'hamming_loss': hamming_loss,
        'example_accuracy': example_accuracy,
        'example_precision': example_precision,
        'example_recall': example_recall,
        'example_f1': example_f1,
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
    print("Prequential Evaluation on Real Datasets")
    print("=" * 60)
    
    # Find all ARFF files in datasets folder
    datasets_path = 'datasets'
    arff_files = [f for f in os.listdir(datasets_path) if f.endswith('.arff')]
    arff_files.sort()
    
    # Start from specific dataset (for resuming)
    # start_from = 'Stackex_chess.arff'
    # if start_from in arff_files:
    #     start_idx = arff_files.index(start_from)
    #     arff_files = arff_files[start_idx:]
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {f}")
    
    # Create output file with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'results_realdata_{timestamp}.csv'
    
    # Run experiments and save after each dataset
    results = []
    for arff_file in arff_files:
        arff_path = os.path.join(datasets_path, arff_file)
        dataset_name = arff_file.replace('.arff', '')
        try:
            result = run_experiment_realdata(arff_path, dataset_name)
            results.append(result)
            
            # Save incrementally after each dataset
            results_df = pd.DataFrame(results)
            results_df.to_csv(output_file, index=False)
            print(f"   [Saved to {output_file}]")
        except Exception as e:
            print(f"   ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Final DataFrame
    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")
    
    # Print summary table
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
    
    # Averages
    print(f"{'AVERAGE':<15} {results_df['subset_accuracy'].mean():>8.4f} {results_df['hamming_score'].mean():>8.4f} "
          f"{results_df['example_accuracy'].mean():>8.4f} {results_df['example_precision'].mean():>8.4f} "
          f"{results_df['example_recall'].mean():>8.4f} {results_df['example_f1'].mean():>8.4f} "
          f"{results_df['micro_f1'].mean():>8.4f} {results_df['macro_f1'].mean():>8.4f}")
    print("=" * 140)


if __name__ == "__main__":
    main()
