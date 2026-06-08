
import numpy as np
from typing import List, Dict, Optional


K_VALUES = np.array([1, 3, 5, 7], dtype=int)
K_INDEX = {int(k): i for i, k in enumerate(K_VALUES)}


class MLSAkNN:
    
    def __init__(
        self,
        max_window_size: int = 1000,
        min_window_size: int = 50,
        penalty: float = 1.0,
        reduction_ratio: float = 0.5,
        metric: str = 'subset_accuracy',
        k_history_size: int = 100
    ):
        self.max_window_size = max_window_size
        self.min_window_size = min_window_size
        self.penalty = penalty
        self.reduction_ratio = reduction_ratio
        self.metric = metric
        self.k_history_size = k_history_size
        
        self.num_labels: Optional[int] = None
        self.num_features: Optional[int] = None
        self._initialized = False
        
    def _initialize(self, X: np.ndarray, y: np.ndarray):
        self.num_features = X.shape[0] if X.ndim == 1 else X.shape[1]
        self.num_labels = y.shape[0] if y.ndim == 1 else y.shape[1]
        
        self.window_X: List[np.ndarray] = []
        self.window_y: List[np.ndarray] = []
        
        self.distance_matrix: List[np.ndarray] = []
        
        self.attribute_range_min = np.full(self.num_features, np.inf)
        self.attribute_range_max = np.full(self.num_features, -np.inf)
        
        self.label_instance_mask: List[np.ndarray] = []
        
        self.prediction_histories: Dict[int, List[int]] = {}
        
        self.errors: Dict[int, int] = {}
        
        self.current_k = np.full(self.num_labels, 3, dtype=int)
        
        self.k_metric_history: List[List[List[int]]] = [
            [[] for _ in range(self.num_labels)] for _ in range(4)
        ]
        
        self._initialized = True
        
    def reset(self):
        if self._initialized:
            self.window_X = []
            self.window_y = []
            self.distance_matrix = []
            self.attribute_range_min = np.full(self.num_features, np.inf)
            self.attribute_range_max = np.full(self.num_features, -np.inf)
            self.label_instance_mask = []
            self.prediction_histories = {}
            self.errors = {}
            self.current_k = np.full(self.num_labels, 3, dtype=int)
            self.k_metric_history = [
                [[] for _ in range(self.num_labels)] for _ in range(4)
            ]
    
    def _update_ranges(self, X: np.ndarray):
        self.attribute_range_min = np.minimum(self.attribute_range_min, X)
        self.attribute_range_max = np.maximum(self.attribute_range_max, X)
    
    def _compute_distances_to_array(self, X: np.ndarray, X_window: np.ndarray) -> np.ndarray:
        if len(X_window) == 0:
            return np.array([], dtype=float)

        range_diff = self.attribute_range_max - self.attribute_range_min
        valid_mask = range_diff != 0

        if not np.any(valid_mask):
            return np.zeros(len(X_window), dtype=float)

        X_valid = X[valid_mask]
        mins = self.attribute_range_min[valid_mask]
        ranges = range_diff[valid_mask]

        x_norm = (X_valid - mins) / ranges
        window_norm = (X_window[:, valid_mask] - mins) / ranges
        diff = window_norm - x_norm
        return np.sqrt(np.einsum('ij,ij->i', diff, diff))
    
    def _compute_distances_to_window(self, X: np.ndarray) -> np.ndarray:
        X_window = np.asarray(self.window_X, dtype=float)
        return self._compute_distances_to_array(X, X_window)
    
    def _get_metric_sums(self, y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> int:
        y_pred_binary = (y_pred >= threshold).astype(int)
        return int(np.sum(y_true == y_pred_binary))
    
    def _get_metric_from_history(self, history: List[int]) -> float:
        if len(history) == 0:
            return 0.0
            
        if self.metric == 'subset_accuracy':
            return sum(1 for h in history if h == self.num_labels) / len(history)
        else:  # hamming_score
            return sum(h / self.num_labels for h in history) / len(history)

    def _remember_k_metric(self, k_index: int, label: int, correct: bool):
        hist = self.k_metric_history[k_index][label]
        hist.append(int(correct))
        if len(hist) > self.k_history_size:
            hist.pop(0)
    
    def _n_arg_min(self, n: int, values: np.ndarray, start_idx: int, end_idx: int, label: int) -> List[int]:
        indices = []
        used = set()
        
        for _ in range(n):
            min_value = np.inf
            min_idx = -1
            
            for j in range(start_idx, end_idx + 1):
                if j < len(self.label_instance_mask) and self.label_instance_mask[j][label] == 1:
                    if j not in used and values[j] < min_value:
                        min_value = values[j]
                        min_idx = j
            
            if min_idx != -1:
                indices.append(min_idx)
                used.add(min_idx)
            else:
                break
                
        return indices
    
    def _get_prediction_for_label(self, nn_indices: List[int], label: int) -> float:
        if len(nn_indices) == 0:
            return 0.0
            
        count = sum(1 for idx in nn_indices if self.window_y[idx][label] == 1)
        return count / len(nn_indices)
    
    def _get_test_train_pred_history(self, start_idx: int) -> List[int]:
        prediction_history = []
        
        for i in range(start_idx, len(self.window_X)):
            predictions = np.zeros(self.num_labels)
            
            for l in range(self.num_labels):
                k = min(self.current_k[l], i - start_idx)
                if k > 0:
                    nn_indices = self._n_arg_min(k, self.distance_matrix[i], start_idx, i - 1, l)
                    predictions[l] = self._get_prediction_for_label(nn_indices, l)
            
            prediction_history.append(self._get_metric_sums(self.window_y[i], predictions))
        
        return prediction_history
    
    def _get_incremental_test_train_pred_history(
        self, start_idx: int, prediction_history: List[int]
    ) -> List[int]:
        for i in range(start_idx + len(prediction_history), len(self.window_X)):
            predictions = np.zeros(self.num_labels)
            
            for l in range(self.num_labels):
                k = min(self.current_k[l], len(self.distance_matrix[i]))
                if k > 0:
                    nn_indices = self._n_arg_min(k, self.distance_matrix[i], start_idx, i - 1, l)
                    predictions[l] = self._get_prediction_for_label(nn_indices, l)
            
            prediction_history.append(self._get_metric_sums(self.window_y[i], predictions))
        
        return prediction_history
    
    def _adapt_histories(self, num_deletions: int):
        for _ in range(num_deletions):
            if not self.prediction_histories:
                break
            min_key = min(self.prediction_histories.keys())
            del self.prediction_histories[min_key]
            
            if self.prediction_histories:
                keys = sorted(self.prediction_histories.keys())
                new_histories = {}
                for key in keys:
                    new_histories[key - min_key] = self.prediction_histories[key]
                self.prediction_histories = new_histories
    
    def _get_new_window_size(self) -> int:
        num_samples = len(self.window_X)
        
        if num_samples < 2 * self.min_window_size:
            return num_samples
        
        num_samples_range = [num_samples]
        while num_samples_range[-1] >= 2 * self.min_window_size:
            num_samples_range.append(int(num_samples_range[-1] * self.reduction_ratio))
        
        valid_indices = {num_samples - size for size in num_samples_range}
        self.prediction_histories = {
            k: v for k, v in self.prediction_histories.items() if k in valid_indices
        }
        
        metric_list = []
        for size in num_samples_range:
            idx = num_samples - size
            
            if idx in self.prediction_histories:
                pred_history = self._get_incremental_test_train_pred_history(
                    idx, self.prediction_histories[idx]
                )
            else:
                pred_history = self._get_test_train_pred_history(idx)
            
            self.prediction_histories[idx] = pred_history
            metric_list.append(self._get_metric_from_history(pred_history))
        
        max_metric_idx = np.argmax(metric_list)
        window_size = num_samples_range[max_metric_idx]
        
        if window_size < num_samples:
            self._adapt_histories(max_metric_idx)
        
        return window_size
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> 'MLSAkNN':
        X = np.asarray(X).flatten()
        y = np.asarray(y).flatten()
        
        if not self._initialized:
            self._initialize(X, y)
        
        self._update_ranges(X)
        
        self.window_X.append(X.copy())
        self.window_y.append(y.copy())
        
        self.label_instance_mask.append(np.ones(self.num_labels, dtype=int))
        
        distances = self._compute_distances_to_window(X)
        self.distance_matrix.append(distances.copy())
        
        indices_to_remove = []
        for idx, error_count in list(self.errors.items()):
            if error_count > self.penalty * self.num_labels:
                indices_to_remove.append(idx)
        
        for idx in sorted(indices_to_remove, reverse=True):
            if idx < len(self.window_X):
                self.window_X.pop(idx)
                self.window_y.pop(idx)
                self.label_instance_mask.pop(idx)
                self.distance_matrix.pop(idx)
                
                for i in range(idx, len(self.distance_matrix)):
                    if i < len(self.distance_matrix):
                        self.distance_matrix[i] = np.delete(self.distance_matrix[i], idx)
                
                del self.errors[idx]
                
                new_errors = {}
                for k, v in self.errors.items():
                    if k > idx:
                        new_errors[k - 1] = v
                    else:
                        new_errors[k] = v
                self.errors = new_errors
        
        new_window_size = self._get_new_window_size()
        window_size = len(self.window_X)
        
        if new_window_size < window_size:
            diff = window_size - new_window_size
            
            self.window_X = self.window_X[diff:]
            self.window_y = self.window_y[diff:]
            self.label_instance_mask = self.label_instance_mask[diff:]
            
            self.distance_matrix = self.distance_matrix[diff:]
            for i in range(len(self.distance_matrix)):
                self.distance_matrix[i] = self.distance_matrix[i][diff:]
            
            new_errors = {}
            for k, v in self.errors.items():
                if k >= diff:
                    new_errors[k - diff] = v
            self.errors = new_errors
        
        if len(self.window_X) == self.max_window_size:
            self.window_X.pop(0)
            self.window_y.pop(0)
            self.label_instance_mask.pop(0)
            self.distance_matrix.pop(0)
            
            for i in range(len(self.distance_matrix)):
                self.distance_matrix[i] = self.distance_matrix[i][1:]
            
            if 0 in self.errors:
                del self.errors[0]
            new_errors = {}
            for k, v in self.errors.items():
                new_errors[k - 1] = v
            self.errors = new_errors
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._initialized or len(self.window_X) == 0:
            return np.zeros(self.num_labels if self.num_labels else 1)
        
        X = np.asarray(X).flatten()
        
        X_window = np.asarray(self.window_X, dtype=float)
        Y_window = np.asarray(self.window_y, dtype=int)
        label_mask = np.asarray(self.label_instance_mask, dtype=int)

        distances = self._compute_distances_to_array(X, X_window)
        order = np.lexsort((-np.arange(len(distances)), distances))

        predictions = np.zeros(self.num_labels)

        for j in range(self.num_labels):
            active_order = order[label_mask[order, j] == 1]
            if len(active_order) == 0:
                continue

            k = min(int(self.current_k[j]), len(active_order))
            nn_indices = active_order[:k]
            predictions[j] = np.mean(Y_window[nn_indices, j])

        return predictions
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def predict_proba_and_train(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X = np.asarray(X).flatten()
        y = np.asarray(y).flatten()
        
        if not self._initialized:
            self._initialize(X, y)
            self.partial_fit(X, y)
            return np.zeros(self.num_labels)
        
        if len(self.window_X) == 0:
            self.partial_fit(X, y)
            return np.zeros(self.num_labels)
        
        distances = self._compute_distances_to_window(X)
        
        predictions = np.zeros(self.num_labels)
        
        for j in range(self.num_labels):
            positives = 0
            total_votes = 0
            distances_local = distances.copy()
            modify = True
            added = [False] * len(K_VALUES)
            
            for _ in range(len(distances_local)):
                min_idx = -1
                min_distance = np.inf
                
                for nn in range(len(distances_local)):
                    if distances_local[nn] <= min_distance:
                        min_distance = distances_local[nn]
                        min_idx = nn
                
                if min_idx == -1:
                    break
                
                distances_local[min_idx] = np.inf
                enter = False
                
                if self.label_instance_mask[min_idx][j] == 1:
                    if self.window_y[min_idx][j] == 1:
                        positives += 1
                    total_votes += 1
                    enter = True
                    
                    if modify and self.window_y[min_idx][j] != y[j]:
                        self.label_instance_mask[min_idx][j] = 0
                        
                        if min_idx not in self.errors:
                            self.errors[min_idx] = 1
                        else:
                            self.errors[min_idx] += 1
                else:
                    if modify and self.window_y[min_idx][j] == y[j]:
                        self.label_instance_mask[min_idx][j] = 1
                
                if total_votes in K_INDEX and enter:
                    relative_freq = positives / total_votes
                    k_index = K_INDEX[total_votes]
                    self._remember_k_metric(k_index, j, int(relative_freq >= 0.5) == y[j])
                    added[k_index] = True
                    if total_votes == self.current_k[j]:
                        predictions[j] = relative_freq
                        modify = False
                    
                    if total_votes == 7:
                        break
            
            for k_index in range(len(K_VALUES)):
                if not added[k_index]:
                    self._remember_k_metric(k_index, j, y[j] == 0)
        
        for j in range(self.num_labels):
            histories = [self.k_metric_history[k_index][j] for k_index in range(len(K_VALUES))]
            accuracies = [sum(hist) / len(hist) if hist else 0.0 for hist in histories]
            self.current_k[j] = K_VALUES[int(np.argmax(accuracies))]
        
        self.partial_fit(X, y)
        
        return predictions
    
    def predict_and_train(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba_and_train(X, y)
        return (proba >= threshold).astype(int)
