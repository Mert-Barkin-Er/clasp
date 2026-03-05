"""
Run ML-DynED on all real multi-label datasets with prequential evaluation.
Uses separate train/test splits - trains on train set, then prequential evaluation on test set.
Results are saved to a CSV file.
"""
import numpy as np
from scipy.io import arff as scipy_arff
import arff as liac_arff  # For sparse ARFF support
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from DynED import MLDynED
import os
import glob
from datetime import datetime
import xml.etree.ElementTree as ET
from tqdm import tqdm

# Define known label columns for datasets without XML
KNOWN_LABELS = {
    'yelp': ['IsFoodGood', 'IsServiceGood', 'IsAmbianceGood', 'IsDealsGood', 
             'IsPriceGood', 'IsRatingBad', 'IsRatingModerate', 'IsRatingGood']
}


def parse_labels_from_xml(xml_path):
    """Parse label names from Mulan XML file."""
    if not os.path.exists(xml_path):
        return None
    tree = ET.parse(xml_path)
    root = tree.getroot()
    # Handle namespace
    ns = {'mulan': 'http://mulan.sourceforge.net/labels'}
    labels = []
    for label in root.findall('.//mulan:label', ns):
        labels.append(label.get('name'))
    # If no namespace worked, try without
    if not labels:
        for label in root.findall('.//label'):
            labels.append(label.get('name'))
    return labels if labels else None


def load_real_arff(filepath, label_names=None):
    """
    Load real-world multi-label ARFF file.
    Supports both dense and sparse ARFF formats.
    
    For real datasets:
    - Features can be named Att1, Att2, ... or other names
    - Labels can be named Class1, Class2, ... or specific names from XML
    - Labels can be at the beginning or end of the file
    
    Args:
        filepath: Path to ARFF file
        label_names: List of label column names (from XML) or None to auto-detect
    """
    # Try scipy first (faster for dense), fall back to liac-arff (supports sparse)
    try:
        data, meta = scipy_arff.loadarff(filepath)
        df = pd.DataFrame(data)
    except ValueError:
        # Likely sparse ARFF - use liac-arff
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            arff_data = liac_arff.load(f)
        
        attr_names = [attr[0] for attr in arff_data['attributes']]
        n_attrs = len(attr_names)
        
        # Convert sparse data to dense
        rows = []
        for row in arff_data['data']:
            if isinstance(row, dict):
                # Sparse format: {index: value, ...}
                dense_row = [0.0] * n_attrs
                for idx, val in row.items():
                    dense_row[idx] = val
                rows.append(dense_row)
            else:
                # Dense format
                rows.append(list(row))
        
        df = pd.DataFrame(rows, columns=attr_names)
    
    # Convert bytes to proper types
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
    
    # Identify label columns
    if label_names is not None:
        # Use provided label names
        label_cols = [col for col in label_names if col in df.columns]
    else:
        # Auto-detect: labels are typically columns starting with 'Class'
        label_cols = [col for col in df.columns if col.lower().startswith('class')]
        
        # If no Class columns found, don't auto-detect (requires explicit labels)
        if not label_cols:
            raise ValueError(f"Could not auto-detect labels for {filepath}. Please provide label_names.")
    
    # Feature columns are everything except labels
    feature_cols = [col for col in df.columns if col not in label_cols]
    
    # Encode categorical features
    for col in feature_cols:
        if df[col].dtype == object:
            df[col] = pd.Categorical(df[col]).codes.astype(float)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # Ensure labels are integer
    for col in label_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    X = df[feature_cols].values.astype(float).tolist()
    Y = df[label_cols].values.astype(int).tolist()
    
    return X, Y, feature_cols, label_cols


def find_train_test_files(dataset_folder):
    """
    Find train and test ARFF files in a dataset folder.
    Handles different naming conventions:
    - name-train.arff / name-test.arff
    - nameTrain.arff / nameTest.arff
    """
    files = os.listdir(dataset_folder)
    arff_files = [f for f in files if f.endswith('.arff')]
    
    train_file = None
    test_file = None
    
    for f in arff_files:
        f_lower = f.lower()
        if 'train' in f_lower:
            train_file = os.path.join(dataset_folder, f)
        elif 'test' in f_lower:
            test_file = os.path.join(dataset_folder, f)
    
    return train_file, test_file


def find_xml_file(dataset_folder):
    """Find XML label definition file."""
    files = os.listdir(dataset_folder)
    xml_files = [f for f in files if f.endswith('.xml')]
    if xml_files:
        return os.path.join(dataset_folder, xml_files[0])
    return None


def run_experiment_realdata(dataset_folder, dataset_name):
    """
    Run prequential evaluation on a real dataset.
    
    Args:
        dataset_folder: Path to the dataset folder
        dataset_name: Name of the dataset
    
    Returns a dictionary of results.
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Find train and test files
    train_file, test_file = find_train_test_files(dataset_folder)
    
    if train_file is None or test_file is None:
        raise ValueError(f"Could not find train/test files in {dataset_folder}")
    
    print(f"   Train: {os.path.basename(train_file)}")
    print(f"   Test: {os.path.basename(test_file)}")
    
    # Get label names: 1) Known labels, 2) XML, 3) Auto-detect
    label_names = None
    
    # Check known labels first
    dataset_key = dataset_name.lower()
    if dataset_key in KNOWN_LABELS:
        label_names = KNOWN_LABELS[dataset_key]
        print(f"   Known Labels: {len(label_names)}")
    else:
        # Try to get label names from XML
        xml_file = find_xml_file(dataset_folder)
        if xml_file:
            label_names = parse_labels_from_xml(xml_file)
            if label_names:
                print(f"   XML Labels: {len(label_names)}")
    
    # Load training data
    X_train, Y_train, feature_names, label_cols = load_real_arff(train_file, label_names)
    
    # Load test data with same label columns
    X_test, Y_test, _, _ = load_real_arff(test_file, label_cols)
    
    n_labels = len(label_cols)
    n_features = len(feature_names)
    n_train = len(X_train)
    n_test = len(X_test)
    
    print(f"   Train samples: {n_train}, Test samples: {n_test}")
    print(f"   Features: {n_features}, Labels: {n_labels}")
    
    # Scale features using training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).tolist()
    X_test_scaled = scaler.transform(X_test).tolist()
    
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
    
    # Batch training on training set
    model.fit(X_train_scaled, Y_train)
    
    # Prequential evaluation on test set
    all_y_true = []
    all_y_pred = []
    correct = 0
    drift_count = 0
    prev_lambda = model.lambda_param
    
    for x, y_true in tqdm(zip(X_test_scaled, Y_test), total=n_test, desc="   Evaluating"):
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
    
    # Find all dataset folders in realdata
    realdata_path = 'dataset/realdata'
    dataset_folders = [d for d in os.listdir(realdata_path) 
                       if os.path.isdir(os.path.join(realdata_path, d))]
    dataset_folders.sort()
    
    print(f"\nFound {len(dataset_folders)} datasets:")
    for d in dataset_folders:
        print(f"   - {d}")
    
    # Create output file with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'results_realdata_{timestamp}.csv'
    
    # Run experiments and save after each dataset
    results = []
    for folder in dataset_folders:
        dataset_path = os.path.join(realdata_path, folder)
        dataset_name = folder.replace('-RandomTrainTest-Mulan', '')
        try:
            result = run_experiment_realdata(dataset_path, dataset_name)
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
