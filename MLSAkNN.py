"""
MLSAkNN: Self-Adjusting k Nearest Neighbors for Multi-Label Drifting Data Streams

Python implementation based on the original Java MOA implementation.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


class MLSAkNN:
    """
    Self-Adjusting k Nearest Neighbors for Multi-Label Drifting Data Streams.
    
    This algorithm adapts both the window size and k value per label to handle
    concept drift in multi-label data streams.
    
    Parameters
    ----------
    max_window_size : int, default=1000
        The maximum number of instances to store in the sliding window.
    min_window_size : int, default=50
        The minimum number of instances to store in the sliding window.
    penalty : float, default=1.0
        Penalty ratio for removing instances with high error counts.
    reduction_ratio : float, default=0.5
        Ratio used for bisecting the window during size adaptation.
    metric : str, default='subset_accuracy'
        Metric used to adjust memory. Options: 'subset_accuracy', 'hamming_score'.
    k_history_size : int, default=100
        The history length for determining the K value.
    """
    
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
        
        # Will be initialized when first instance is seen
        self.num_labels: Optional[int] = None
        self.num_features: Optional[int] = None
        self._initialized = False
        
    def _initialize(self, X: np.ndarray, y: np.ndarray):
        """Initialize internal data structures based on first instance."""
        self.num_features = X.shape[0] if X.ndim == 1 else X.shape[1]
        self.num_labels = y.shape[0] if y.ndim == 1 else y.shape[1]
        
        # Sliding window of instances
        self.window_X: List[np.ndarray] = []
        self.window_y: List[np.ndarray] = []
        
        # Distance matrix (upper triangular, stored as list of arrays)
        self.distance_matrix: List[np.ndarray] = []
        
        # Attribute ranges for normalization
        self.attribute_range_min = np.full(self.num_features, np.inf)
        self.attribute_range_max = np.full(self.num_features, -np.inf)
        
        # Label-instance mask: 1 if label-instance pair is active, 0 otherwise
        self.label_instance_mask: List[np.ndarray] = []
        
        # Prediction histories for window size adaptation
        self.prediction_histories: Dict[int, List[int]] = {}
        
        # Error counts per instance (using index in window)
        self.errors: Dict[int, int] = {}
        
        # Current K value per label (initialized to 3)
        self.current_k = np.full(self.num_labels, 3, dtype=int)
        
        # K metric history for K = 1, 3, 5, 7 per label
        # Shape: [4][num_labels] -> list of accuracies
        self.k_metric_history: List[List[List[int]]] = [
            [[] for _ in range(self.num_labels)] for _ in range(4)
        ]
        
        self._initialized = True
        
    def reset(self):
        """Reset the learner to its initial state."""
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
        """Update attribute ranges for normalization."""
        self.attribute_range_min = np.minimum(self.attribute_range_min, X)
        self.attribute_range_max = np.maximum(self.attribute_range_max, X)
    
    def _get_distance(self, X1: np.ndarray, X2: np.ndarray) -> float:
        """
        Compute normalized Euclidean distance between two instances.
        
        Parameters
        ----------
        X1 : np.ndarray
            First instance features.
        X2 : np.ndarray
            Second instance features.
            
        Returns
        -------
        float
            Normalized Euclidean distance.
        """
        range_diff = self.attribute_range_max - self.attribute_range_min
        
        # Avoid division by zero
        valid_mask = range_diff != 0
        
        if not np.any(valid_mask):
            return 0.0
        
        # Normalize values
        val1_norm = np.zeros_like(X1, dtype=float)
        val2_norm = np.zeros_like(X2, dtype=float)
        
        val1_norm[valid_mask] = (X1[valid_mask] - self.attribute_range_min[valid_mask]) / range_diff[valid_mask]
        val2_norm[valid_mask] = (X2[valid_mask] - self.attribute_range_min[valid_mask]) / range_diff[valid_mask]
        
        diff = val1_norm - val2_norm
        return np.sqrt(np.sum(diff * diff))
    
    def _compute_distances_to_window(self, X: np.ndarray) -> np.ndarray:
        """Compute distances from X to all instances in the window."""
        distances = np.array([self._get_distance(X, wx) for wx in self.window_X])
        return distances
    
    def _get_metric_sums(self, y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> int:
        """
        Compute the number of correct predictions.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels.
        y_pred : np.ndarray
            Predicted probabilities for each label.
        threshold : float
            Threshold for converting probabilities to binary predictions.
            
        Returns
        -------
        int
            Number of correct label predictions.
        """
        y_pred_binary = (y_pred >= threshold).astype(int)
        return int(np.sum(y_true == y_pred_binary))
    
    def _get_metric_from_history(self, history: List[int]) -> float:
        """
        Compute metric value from prediction history.
        
        Parameters
        ----------
        history : List[int]
            List of correct prediction counts per instance.
            
        Returns
        -------
        float
            Metric value (Subset Accuracy or Hamming Score).
        """
        if len(history) == 0:
            return 0.0
            
        if self.metric == 'subset_accuracy':
            return sum(1 for h in history if h == self.num_labels) / len(history)
        else:  # hamming_score
            return sum(h / self.num_labels for h in history) / len(history)
    
    def _n_arg_min(self, n: int, values: np.ndarray, start_idx: int, end_idx: int, label: int) -> List[int]:
        """
        Find indices of n smallest values considering label-instance mask.
        
        Parameters
        ----------
        n : int
            Number of indices to return.
        values : np.ndarray
            Array of values to search.
        start_idx : int
            Start index (inclusive).
        end_idx : int
            End index (inclusive).
        label : int
            Label index for mask checking.
            
        Returns
        -------
        List[int]
            Indices of n smallest values.
        """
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
        """
        Get prediction (probability) for a specific label based on nearest neighbors.
        
        Parameters
        ----------
        nn_indices : List[int]
            Indices of nearest neighbors.
        label : int
            Label index.
            
        Returns
        -------
        float
            Probability of positive class.
        """
        if len(nn_indices) == 0:
            return 0.0
            
        count = sum(1 for idx in nn_indices if self.window_y[idx][label] == 1)
        return count / len(nn_indices)
    
    def _get_test_train_pred_history(self, start_idx: int) -> List[int]:
        """
        Create prediction history from scratch using test-then-train evaluation.
        
        Parameters
        ----------
        start_idx : int
            Starting index in the window.
            
        Returns
        -------
        List[int]
            List of correct prediction counts.
        """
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
        """
        Create prediction history incrementally using previous predictions.
        
        Parameters
        ----------
        start_idx : int
            Starting index in the window.
        prediction_history : List[int]
            Existing prediction history to extend.
            
        Returns
        -------
        List[int]
            Extended prediction history.
        """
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
        """
        Remove predictions of largest window sizes and shift remaining accordingly.
        
        Parameters
        ----------
        num_deletions : int
            Number of window size levels to remove.
        """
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
        """
        Determine optimal window size using bisection search.
        
        Returns
        -------
        int
            Optimal window size.
        """
        num_samples = len(self.window_X)
        
        if num_samples < 2 * self.min_window_size:
            return num_samples
        
        # Generate candidate window sizes
        num_samples_range = [num_samples]
        while num_samples_range[-1] >= 2 * self.min_window_size:
            num_samples_range.append(int(num_samples_range[-1] * self.reduction_ratio))
        
        # Clean up prediction histories
        valid_indices = {num_samples - size for size in num_samples_range}
        self.prediction_histories = {
            k: v for k, v in self.prediction_histories.items() if k in valid_indices
        }
        
        # Compute metrics for each candidate size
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
        
        # Find best window size
        max_metric_idx = np.argmax(metric_list)
        window_size = num_samples_range[max_metric_idx]
        
        if window_size < num_samples:
            self._adapt_histories(max_metric_idx)
        
        return window_size
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> 'MLSAkNN':
        """
        Incrementally train the model on a single instance.
        
        Parameters
        ----------
        X : np.ndarray
            Feature vector of shape (n_features,).
        y : np.ndarray
            Label vector of shape (n_labels,).
            
        Returns
        -------
        self
            The fitted estimator.
        """
        X = np.asarray(X).flatten()
        y = np.asarray(y).flatten()
        
        if not self._initialized:
            self._initialize(X, y)
        
        # Update ranges
        self._update_ranges(X)
        
        # Add instance to window
        self.window_X.append(X.copy())
        self.window_y.append(y.copy())
        
        # Initialize mask for new instance
        self.label_instance_mask.append(np.ones(self.num_labels, dtype=int))
        
        # Compute distances to all existing instances
        window_size = len(self.window_X)
        distances = self._compute_distances_to_window(X)
        self.distance_matrix.append(distances.copy())
        
        # Remove instances with too many errors
        indices_to_remove = []
        for idx, error_count in list(self.errors.items()):
            if error_count > self.penalty * self.num_labels:
                indices_to_remove.append(idx)
        
        # Remove in reverse order to maintain correct indices
        for idx in sorted(indices_to_remove, reverse=True):
            if idx < len(self.window_X):
                self.window_X.pop(idx)
                self.window_y.pop(idx)
                self.label_instance_mask.pop(idx)
                self.distance_matrix.pop(idx)
                
                # Update distance matrices
                for i in range(idx, len(self.distance_matrix)):
                    if i < len(self.distance_matrix):
                        self.distance_matrix[i] = np.delete(self.distance_matrix[i], idx)
                
                del self.errors[idx]
                
                # Update error indices
                new_errors = {}
                for k, v in self.errors.items():
                    if k > idx:
                        new_errors[k - 1] = v
                    else:
                        new_errors[k] = v
                self.errors = new_errors
        
        # Get new window size
        new_window_size = self._get_new_window_size()
        window_size = len(self.window_X)
        
        if new_window_size < window_size:
            diff = window_size - new_window_size
            
            # Remove oldest instances
            self.window_X = self.window_X[diff:]
            self.window_y = self.window_y[diff:]
            self.label_instance_mask = self.label_instance_mask[diff:]
            
            # Update distance matrices
            self.distance_matrix = self.distance_matrix[diff:]
            for i in range(len(self.distance_matrix)):
                self.distance_matrix[i] = self.distance_matrix[i][diff:]
            
            # Update error indices
            new_errors = {}
            for k, v in self.errors.items():
                if k >= diff:
                    new_errors[k - diff] = v
            self.errors = new_errors
        
        # Handle max window size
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
        """
        Predict label probabilities for an instance.
        
        Parameters
        ----------
        X : np.ndarray
            Feature vector of shape (n_features,).
            
        Returns
        -------
        np.ndarray
            Predicted probabilities of shape (n_labels,).
        """
        if not self._initialized or len(self.window_X) == 0:
            return np.zeros(self.num_labels if self.num_labels else 1)
        
        X = np.asarray(X).flatten()
        
        # Compute distances to all instances in window
        distances = np.array([self._get_distance(X, wx) for wx in self.window_X])
        
        predictions = np.zeros(self.num_labels)
        
        for j in range(self.num_labels):
            positives = 0
            total_votes = 0
            distances_local = distances.copy()
            
            for _ in range(len(distances_local)):
                # Find closest neighbor
                min_idx = -1
                min_distance = np.inf
                
                for nn in range(len(distances_local)):
                    if distances_local[nn] <= min_distance:
                        min_distance = distances_local[nn]
                        min_idx = nn
                
                if min_idx == -1:
                    break
                
                distances_local[min_idx] = np.inf
                
                # Check if this instance is active for this label
                if self.label_instance_mask[min_idx][j] == 1:
                    if self.window_y[min_idx][j] == 1:
                        positives += 1
                    total_votes += 1
                    
                    if total_votes == self.current_k[j]:
                        predictions[j] = positives / total_votes
                        break
                
                if total_votes >= 7:
                    predictions[j] = positives / total_votes if total_votes > 0 else 0
                    break
            
            if total_votes > 0 and total_votes < self.current_k[j]:
                predictions[j] = positives / total_votes
        
        return predictions
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict labels for an instance.
        
        Parameters
        ----------
        X : np.ndarray
            Feature vector of shape (n_features,).
        threshold : float
            Threshold for converting probabilities to binary predictions.
            
        Returns
        -------
        np.ndarray
            Predicted labels of shape (n_labels,).
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def predict_proba_and_train(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Test-then-train: Make prediction, then update model with true labels.
        
        This method also updates the k-metric history and adapts k values.
        
        Parameters
        ----------
        X : np.ndarray
            Feature vector of shape (n_features,).
        y : np.ndarray
            True label vector of shape (n_labels,).
            
        Returns
        -------
        np.ndarray
            Predicted probabilities of shape (n_labels,).
        """
        X = np.asarray(X).flatten()
        y = np.asarray(y).flatten()
        
        if not self._initialized:
            self._initialize(X, y)
            self.partial_fit(X, y)
            return np.zeros(self.num_labels)
        
        if len(self.window_X) == 0:
            self.partial_fit(X, y)
            return np.zeros(self.num_labels)
        
        # Compute distances to all instances in window
        distances = np.array([self._get_distance(X, wx) for wx in self.window_X])
        
        predictions = np.zeros(self.num_labels)
        
        for j in range(self.num_labels):
            positives = 0
            total_votes = 0
            distances_local = distances.copy()
            modify = True
            added = [False] * 4  # For k = 1, 3, 5, 7
            
            for _ in range(len(distances_local)):
                # Find closest neighbor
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
                
                # Check if this instance is active for this label
                if self.label_instance_mask[min_idx][j] == 1:
                    if self.window_y[min_idx][j] == 1:
                        positives += 1
                    total_votes += 1
                    enter = True
                    
                    # If prediction was misleading, disable the label-instance
                    if modify and self.window_y[min_idx][j] != y[j]:
                        self.label_instance_mask[min_idx][j] = 0
                        
                        if min_idx not in self.errors:
                            self.errors[min_idx] = 1
                        else:
                            self.errors[min_idx] += 1
                else:
                    # Re-enable if it would have been correct
                    if modify and self.window_y[min_idx][j] == y[j]:
                        self.label_instance_mask[min_idx][j] = 1
                
                # Update k-metric history for k = 1, 3, 5, 7
                if total_votes in [1, 3, 5, 7] and enter:
                    relative_freq = positives / total_votes
                    label_pred = 1 if relative_freq >= 0.5 else 0
                    
                    k_index = {1: 0, 3: 1, 5: 2, 7: 3}[total_votes]
                    
                    if label_pred == y[j]:
                        self.k_metric_history[k_index][j].append(1)
                    else:
                        self.k_metric_history[k_index][j].append(0)
                    
                    added[k_index] = True
                    
                    if len(self.k_metric_history[k_index][j]) > self.k_history_size:
                        self.k_metric_history[k_index][j].pop(0)
                    
                    if total_votes == self.current_k[j]:
                        predictions[j] = relative_freq
                        modify = False
                    
                    if total_votes == 7:
                        break
            
            # Add entries for k values not encountered
            for k_index in range(4):
                if not added[k_index]:
                    label_pred = 0
                    if label_pred == y[j]:
                        self.k_metric_history[k_index][j].append(1)
                    else:
                        self.k_metric_history[k_index][j].append(0)
                    
                    if len(self.k_metric_history[k_index][j]) > self.k_history_size:
                        self.k_metric_history[k_index][j].pop(0)
        
        # Adapt current k to best accuracy
        k_values = [1, 3, 5, 7]
        for j in range(self.num_labels):
            accuracies = []
            for k_index in range(4):
                if len(self.k_metric_history[k_index][j]) > 0:
                    acc = sum(self.k_metric_history[k_index][j]) / len(self.k_metric_history[k_index][j])
                else:
                    acc = 0.0
                accuracies.append(acc)
            
            best_k_index = np.argmax(accuracies)
            self.current_k[j] = k_values[best_k_index]
        
        # Train on the instance
        self.partial_fit(X, y)
        
        return predictions
    
    def predict_and_train(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Test-then-train: Make prediction, then update model with true labels.
        
        Parameters
        ----------
        X : np.ndarray
            Feature vector of shape (n_features,).
        y : np.ndarray
            True label vector of shape (n_labels,).
        threshold : float
            Threshold for converting probabilities to binary predictions.
            
        Returns
        -------
        np.ndarray
            Predicted labels of shape (n_labels,).
        """
        proba = self.predict_proba_and_train(X, y)
        return (proba >= threshold).astype(int)


if __name__ == "__main__":
    # Simple test
    np.random.seed(42)
    
    # Generate synthetic multi-label data
    n_samples = 500
    n_features = 10
    n_labels = 5
    
    X = np.random.randn(n_samples, n_features)
    y = (np.random.rand(n_samples, n_labels) > 0.7).astype(int)
    
    # Create and test the model
    model = MLSAkNN(
        max_window_size=100,
        min_window_size=10,
        k_history_size=50
    )
    
    correct = 0
    total = 0
    
    for i in range(n_samples):
        pred = model.predict_and_train(X[i], y[i])
        correct += np.sum(pred == y[i])
        total += n_labels
        
        if (i + 1) % 100 == 0:
            print(f"Instance {i + 1}: Hamming Score = {correct / total:.4f}")
    
    print(f"\nFinal Hamming Score: {correct / total:.4f}")
    print(f"Window size: {len(model.window_X)}")
    print(f"Current K values: {model.current_k}")
