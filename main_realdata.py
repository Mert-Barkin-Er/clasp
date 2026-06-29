import csv
import io
import re
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from DynED import MLDynED
import os
from datetime import datetime
from tqdm import tqdm
import traceback

try:
    import arff as liac_arff  # For sparse ARFF support
except ModuleNotFoundError:
    liac_arff = None


PARALLEL_DATASET_WORKERS = min(4, os.cpu_count() or 1)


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
    if liac_arff is not None:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            arff_data = liac_arff.load(f)

        relation = arff_data.get('relation', '')
        attr_names = []
        attr_types = []
        for attr in arff_data['attributes']:
            attr_names.append(attr[0])
            attr_types.append(attr[1])

        n_attrs = len(attr_names)

        rows = []
        for row in arff_data['data']:
            if isinstance(row, dict):
                dense_row = [0.0] * n_attrs
                for idx, val in row.items():
                    dense_row[idx] = val
                rows.append(dense_row)
            else:
                rows.append(list(row))

        df = pd.DataFrame(rows, columns=attr_names)
    else:
        df, attr_names, attr_types, relation = load_arff_without_liac(filepath)

    n_attrs = len(attr_names)
    
    label_cols = []
    feature_cols = []
    
    binary_cols = []
    non_binary_cols = []
    
    for i, (name, atype) in enumerate(zip(attr_names, attr_types)):
        is_binary = False
        if isinstance(atype, (list, tuple)):
            atype_set = set(str(v) for v in atype)
            if atype_set == {'0', '1'} or atype_set == {0, 1}:
                is_binary = True
        
        if is_binary:
            binary_cols.append(name)
        else:
            non_binary_cols.append(name)
    
    if len(non_binary_cols) == 0:
        feature_cols, label_cols = split_all_binary_columns(attr_names, relation)
    else:
        label_cols = binary_cols
        feature_cols = non_binary_cols
    
    if not label_cols:
        raise ValueError(f"No label columns detected in {filepath}")
    
    if not feature_cols:
        raise ValueError(f"No feature columns detected in {filepath}. "
                        f"Total attributes: {n_attrs}, Binary attributes: {len(binary_cols)}")
    
    for col in feature_cols:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col], errors='raise')
            except:
                df[col] = pd.Categorical(df[col]).codes.astype(float)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    for col in label_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    X = df[feature_cols].values.astype(float)
    Y = df[label_cols].values.astype(int)
    
    return X, Y, feature_cols, label_cols


def run_experiment_realdata(arff_path, dataset_name, show_progress=True):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    X, Y, feature_names, label_names = load_single_arff(arff_path)
    
    n_total = len(X)
    n_labels = len(label_names)
    n_features = len(feature_names)
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=42, shuffle=False
    )
    
    n_train = len(X_train)
    n_test = len(X_test)
    
    print(f"   Total samples: {n_total}, Train: {n_train}, Test: {n_test}")
    print(f"   Features: {n_features}, Labels: {n_labels}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    Y_train = np.asarray(Y_train, dtype=int)
    Y_test = np.asarray(Y_test, dtype=int)
    
    np.random.seed(42)
    model = MLDynED(
        n_labels=n_labels,
        pool_size=20,
        active_size=5,
        lambda_init=0.5,
        lambda_delta=0.1,
        window_size=max(1, min(500, n_train // 2))  # Adapt window size to dataset size
    )
    
    warmup_size = min(500, len(X_train_scaled))
    model.fit(X_train_scaled[:warmup_size], Y_train[:warmup_size], show_progress=show_progress)
    
    n_remaining_train = len(X_train_scaled) - warmup_size
    if n_remaining_train > 0:
        train_stream = zip(X_train_scaled[warmup_size:], Y_train[warmup_size:])
        for x, y_true in tqdm(train_stream, total=n_remaining_train, desc="   Learning (train)", disable=not show_progress):
            y_pred = model.predict(x)
            model.learn_one(x, y_true, y_pred=y_pred)
    
    all_y_true = []
    all_y_pred = []
    correct = 0
    drift_count = 0
    prev_lambda = model.lambda_param
    
    for x, y_true in tqdm(zip(X_test_scaled, Y_test), total=n_test, desc="   Evaluating (test)", disable=not show_progress):
        y_pred = model.predict(x)
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)
        if np.array_equal(y_pred, y_true):
            correct += 1
        
        model.learn_one(x, y_true, y_pred=y_pred)
        
        if model.lambda_param < prev_lambda:
            drift_count += 1
        prev_lambda = model.lambda_param
    
    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)
    
    hamming_loss = np.mean(y_true_arr != y_pred_arr)
    hamming_score = 1 - hamming_loss
    
    exact_match = correct / n_test if n_test > 0 else 0.0
    subset_accuracy = exact_match
    
    tp = np.sum((y_true_arr == 1) & (y_pred_arr == 1), axis=1)
    fp = np.sum((y_true_arr == 0) & (y_pred_arr == 1), axis=1)
    fn = np.sum((y_true_arr == 1) & (y_pred_arr == 0), axis=1)
    tn = np.sum((y_true_arr == 0) & (y_pred_arr == 0), axis=1)

    ex_precisions = safe_divide(tp, tp + fp)
    ex_recalls = safe_divide(tp, tp + fn)
    ex_f1s = safe_divide(2 * ex_precisions * ex_recalls, ex_precisions + ex_recalls)
    ex_accuracies = (tp + tn) / n_labels if n_labels > 0 else np.zeros_like(tp, dtype=float)

    example_accuracy = np.mean(ex_accuracies)
    example_precision = np.mean(ex_precisions)
    example_recall = np.mean(ex_recalls)
    example_f1 = np.mean(ex_f1s)
    
    micro_precision = precision_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_arr, y_pred_arr, average='micro', zero_division=0)
    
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


def run_experiment_worker(arff_path, dataset_name):
    log = io.StringIO()
    with redirect_stdout(log):
        result = run_experiment_realdata(arff_path, dataset_name, show_progress=False)
    return result, log.getvalue()


def main():
    print("=" * 60)
    print("ML-DynED: Multi-Label Dynamic Ensemble Diversity")
    print("Prequential Evaluation on Real Datasets")
    print("=" * 60)
    
    datasets_path = 'datasets'
    arff_files = [f for f in os.listdir(datasets_path) if f.endswith('.arff')]
    arff_files.sort()
    
    start_from = 'Bibtex.arff'
    if start_from in arff_files:
        start_idx = arff_files.index(start_from)
        arff_files = arff_files[start_idx:]
    
    print(f"\nFound {len(arff_files)} datasets:")
    for f in arff_files:
        print(f"   - {f}")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'results_realdata_{timestamp}.csv'
    
    results = []
    dataset_order = {f.replace('.arff', ''): i for i, f in enumerate(arff_files)}

    def save_results():
        ordered = sorted(results, key=lambda r: dataset_order.get(r['dataset'], len(dataset_order)))
        pd.DataFrame(ordered).to_csv(output_file, index=False)
        print(f"   [Saved to {output_file}]")
        return ordered

    if PARALLEL_DATASET_WORKERS <= 1 or len(arff_files) <= 1:
        for arff_file in arff_files:
            arff_path = os.path.join(datasets_path, arff_file)
            dataset_name = arff_file.replace('.arff', '')
            try:
                results.append(run_experiment_realdata(arff_path, dataset_name))
                save_results()
            except Exception as e:
                print(f"   ERROR: {e}")
                traceback.print_exc()
                continue
    else:
        worker_count = min(PARALLEL_DATASET_WORKERS, len(arff_files))
        print(f"\nRunning up to {worker_count} datasets at the same time")
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    run_experiment_worker,
                    os.path.join(datasets_path, arff_file),
                    arff_file.replace('.arff', '')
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
