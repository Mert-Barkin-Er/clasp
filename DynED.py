import numpy as np
from collections import deque
from river import drift
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
import hashlib
import warnings
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

# Suppress convergence warnings for SGDClassifier in online learning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


class LD3:
    """
    Label Dependency Drift Detector (LD3)
    Detects drift in label correlation structure for multi-label streams.
    """
    def __init__(self, window_size=500, threshold=0.3):
        self.window_size = window_size
        self.threshold = threshold  # Increased from 0.1 to reduce false drift detection
        self.reference_window = deque(maxlen=window_size)
        self.current_window = deque(maxlen=window_size)
        self.reference_cooccurrence = None
        self.drift_detected = False
        
    def _compute_cooccurrence_matrix(self, labels_list):
        """Calculate Label Co-occurrence Matrix for a window."""
        if len(labels_list) == 0:
            return None
        n_labels = len(labels_list[0])
        cooccurrence = np.zeros((n_labels, n_labels))
        for labels in labels_list:
            labels = np.array(labels)
            cooccurrence += np.outer(labels, labels)
        # Normalize
        cooccurrence = cooccurrence / len(labels_list)
        return cooccurrence
    
    def _cooccurrence_to_ranking(self, cooccurrence):
        """Convert correlation strengths into a ranking per label."""
        if cooccurrence is None:
            return None
        n_labels = cooccurrence.shape[0]
        rankings = []
        for i in range(n_labels):
            # Get correlation values for label i (excluding self)
            correlations = cooccurrence[i].copy()
            correlations[i] = -np.inf  # Exclude self
            # Rank by correlation strength (descending)
            ranking = np.argsort(-correlations)
            rankings.append(ranking)
        return rankings
    
    def _rank_fusion_distance(self, ranking1, ranking2):
        """Measure distance between two ranking structures using rank fusion."""
        if ranking1 is None or ranking2 is None:
            return 0.0
        total_distance = 0.0
        n_labels = len(ranking1)
        for i in range(n_labels):
            # Kendall tau-like distance for each label's ranking
            r1, r2 = ranking1[i], ranking2[i]
            # Count inversions
            inversions = 0
            for j in range(len(r1)):
                for k in range(j + 1, len(r1)):
                    if (r1[j] < r1[k]) != (r2[j] < r2[k]):
                        inversions += 1
            max_inversions = len(r1) * (len(r1) - 1) / 2
            total_distance += inversions / max_inversions if max_inversions > 0 else 0
        return total_distance / n_labels
    
    def update(self, y):
        """Update detector with new label vector."""
        self.current_window.append(y)
        
        # Initialize reference window
        if self.reference_cooccurrence is None and len(self.current_window) >= self.window_size:
            self.reference_cooccurrence = self._compute_cooccurrence_matrix(list(self.current_window))
            self.reference_window = deque(self.current_window, maxlen=self.window_size)
            return
        
        # Check for drift when window is full
        if len(self.current_window) >= self.window_size and self.reference_cooccurrence is not None:
            current_cooccurrence = self._compute_cooccurrence_matrix(list(self.current_window))
            
            ref_ranking = self._cooccurrence_to_ranking(self.reference_cooccurrence)
            curr_ranking = self._cooccurrence_to_ranking(current_cooccurrence)
            
            distance = self._rank_fusion_distance(ref_ranking, curr_ranking)
            
            if distance > self.threshold:
                self.drift_detected = True
                # Update reference to current
                self.reference_cooccurrence = current_cooccurrence
            else:
                self.drift_detected = False
    
    def reset(self):
        """Reset the reference window after drift handling."""
        self.reference_cooccurrence = self._compute_cooccurrence_matrix(list(self.current_window))


class LSHUndersampler:
    """
    LSH-Based Undersampler for handling class imbalance in multi-label streams.
    Uses Locality Sensitive Hashing to bucket instances by label vectors.
    """
    def __init__(self, n_hash_tables=5, n_hash_bits=8):
        self.n_hash_tables = n_hash_tables
        self.n_hash_bits = n_hash_bits
        self.hash_functions = self._generate_hash_functions()
        
    def _generate_hash_functions(self):
        """Generate random hash functions for LSH."""
        return [np.random.randn(self.n_hash_bits) for _ in range(self.n_hash_tables)]
    
    def _hash_label_vector(self, y, table_idx):
        """Hash a label vector to a bucket."""
        y_arr = np.array(y)
        # Pad or truncate to match hash dimension
        if len(y_arr) < self.n_hash_bits:
            y_arr = np.pad(y_arr, (0, self.n_hash_bits - len(y_arr)))
        else:
            y_arr = y_arr[:self.n_hash_bits]
        projection = np.dot(self.hash_functions[table_idx][:len(y)], y[:len(self.hash_functions[table_idx])])
        return int(projection > 0)
    
    def _get_bucket_key(self, y):
        """Get combined bucket key across all hash tables."""
        keys = [self._hash_label_vector(y, i) for i in range(self.n_hash_tables)]
        return tuple(keys)
    
    def undersample(self, X, Y, target_ratio=0.5):
        """
        Undersample frequent label sets (majority buckets) to create balanced training set.
        
        Args:
            X: Feature matrix
            Y: Label matrix
            target_ratio: Target ratio for undersampling majority buckets
        
        Returns:
            X_balanced, Y_balanced: Balanced dataset
        """
        # Bucket instances by label vectors
        buckets = {}
        for i, y in enumerate(Y):
            key = self._get_bucket_key(y)
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(i)
        
        # Find median bucket size
        bucket_sizes = [len(b) for b in buckets.values()]
        median_size = int(np.median(bucket_sizes))
        
        # Undersample majority buckets
        selected_indices = []
        for key, indices in buckets.items():
            if len(indices) > median_size:
                # Undersample to target_ratio * original size or median, whichever is larger
                n_samples = max(median_size, int(len(indices) * target_ratio))
                selected = np.random.choice(indices, size=min(n_samples, len(indices)), replace=False)
                selected_indices.extend(selected)
            else:
                # Keep all samples from minority buckets
                selected_indices.extend(indices)
        
        return [X[i] for i in selected_indices], [Y[i] for i in selected_indices]


class BaseClassifier:
    """Abstract base classifier for multi-label learning."""
    def __init__(self):
        self.classifier_type = "base"
        self.id: str = ""
        
    def fit(self, X, Y):
        raise NotImplementedError
        
    def predict(self, x):
        raise NotImplementedError
    
    def predict_proba(self, x):
        """Return probability estimates for each label."""
        raise NotImplementedError
    
    def partial_fit(self, x, y):
        raise NotImplementedError


def _make_online_binary_clf(random_state: int = 0) -> SGDClassifier:
    """Create an sklearn SGDClassifier optimized for online learning."""
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        learning_rate="optimal",
        fit_intercept=True,
        random_state=random_state,
        max_iter=5,  # Few iterations since we use partial_fit for online learning
        tol=None,    # Disable early stopping for speed
        warm_start=True  # Allow incremental refinement
    )


class MLHT(BaseClassifier):
    """
    Multi-Label Hoeffding Tree (Binary Relevance with SGD).
    Optimized with sparse label tracking - only trains/predicts active labels.
    """
    def __init__(self, n_labels):
        super().__init__()
        self.classifier_type = "MLHT"
        self.n_labels = n_labels
        self.classifiers = [_make_online_binary_clf(i) for i in range(n_labels)]
        self.fitted = np.zeros(n_labels, dtype=bool)
        # Sparse label tracking: only train/predict labels that have appeared
        self.active_labels = set()  # Labels seen with y=1 at least once
        self._x_buf = None  # Reusable buffer for input

    def fit(self, X, Y):
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.int32)
        # Pre-compute which labels have variance (faster than checking per-label)
        label_sums = Y_arr.sum(axis=0)
        n_samples = Y_arr.shape[0]
        # Labels with at least 1 positive AND at least 1 negative (have variance)
        trainable = np.where((label_sums > 0) & (label_sums < n_samples))[0]
        self.active_labels = set(trainable.tolist())
        
        # Only train labels with variance
        for k in trainable:
            yk = Y_arr[:, k]
            self.classifiers[k].fit(X_arr, yk)
            self.fitted[k] = True

    def partial_fit(self, x, y):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(y, dtype=np.int32)
        
        # Fast path: check for new positive labels first
        new_positives = np.where(y_arr == 1)[0]
        for k in new_positives:
            if k not in self.active_labels:
                self.active_labels.add(k)
        
        # Only train active labels (iterate set directly, not all labels)
        for k in self.active_labels:
            self.classifiers[k].partial_fit(x_arr, [int(y_arr[k])], classes=[0, 1])
            self.fitted[k] = True

    def predict(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.int32)
        # Only predict active labels (others default to 0)
        for k in self.active_labels:
            if self.fitted[k]:
                out[k] = int(self.classifiers[k].predict(x_arr)[0])
        return out.tolist()

    def predict_proba(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        probs = np.full(self.n_labels, 0.5, dtype=np.float64)  # Default 0.5 for inactive
        # Only compute probabilities for active labels
        for k in self.active_labels:
            if self.fitted[k]:
                try:
                    p = self.classifiers[k].predict_proba(x_arr)[0]
                    probs[k] = float(p[1]) if len(p) == 2 else 0.5
                except:
                    pass
        return probs.tolist()


class RandomizedClassifierChain(BaseClassifier):
    def __init__(self, n_labels):
        super().__init__()
        self.classifier_type = "RCC"
        self.n_labels = n_labels
        self.chain_order = np.random.permutation(n_labels)
        self.classifiers = [_make_online_binary_clf(10_000 + i) for i in range(n_labels)]
        self.fitted = [False] * n_labels
        self.n_features: int = 0
        self._buf: np.ndarray = np.empty(0, dtype=float)

    def _ensure_buf(self, x_1d):
        if self.n_features == 0:
            self.n_features = int(x_1d.shape[0])
            self._buf = np.empty(self.n_features + self.n_labels - 1, dtype=float)

    def fit(self, X, Y):
        X_arr = np.asarray(X, dtype=float)
        Y_arr = np.asarray(Y, dtype=int)
        n, d = X_arr.shape
        self.n_features = d
        self._buf = np.empty(d + self.n_labels - 1, dtype=float)
        X_aug = X_arr
        for j, label_idx in enumerate(self.chain_order):
            yj = Y_arr[:, label_idx]
            if len(np.unique(yj)) > 1:
                self.classifiers[j].fit(X_aug, yj)
                self.fitted[j] = True
            if j < self.n_labels - 1:
                col = Y_arr[:, self.chain_order[j]].reshape(n, 1)
                X_aug = np.concatenate([X_aug, col], axis=1)

    def partial_fit(self, x, y):
        x_1d = np.asarray(x, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()
        self._ensure_buf(x_1d)
        self._buf[:self.n_features] = x_1d
        prev = 0
        for j in range(self.n_labels):
            label_idx = int(self.chain_order[j])
            if prev > 0:
                self._buf[self.n_features:self.n_features + prev] = y_arr[self.chain_order[:prev]]
            X_view = self._buf[:self.n_features + prev][None, :]
            self.classifiers[j].partial_fit(X_view, [int(y_arr[label_idx])], classes=[0, 1])
            self.fitted[j] = True
            prev += 1

    def predict(self, x):
        x_1d = np.asarray(x, dtype=float).ravel()
        self._ensure_buf(x_1d)
        self._buf[:self.n_features] = x_1d
        preds = [0] * self.n_labels
        prev_hard_chain = np.zeros(self.n_labels, dtype=int)
        prev = 0
        for j in range(self.n_labels):
            label_idx = int(self.chain_order[j])
            if prev > 0:
                self._buf[self.n_features:self.n_features + prev] = prev_hard_chain[:prev]
            X_view = self._buf[:self.n_features + prev][None, :]
            p = int(self.classifiers[j].predict(X_view)[0]) if self.fitted[j] else 0
            preds[label_idx] = p
            prev_hard_chain[prev] = p
            prev += 1
        return preds

    def predict_proba(self, x):
        x_1d = np.asarray(x, dtype=float).ravel()
        self._ensure_buf(x_1d)
        self._buf[:self.n_features] = x_1d
        probs = [0.5] * self.n_labels
        prev_hard_chain = np.zeros(self.n_labels, dtype=int)
        prev = 0
        for j in range(self.n_labels):
            label_idx = int(self.chain_order[j])
            if prev > 0:
                self._buf[self.n_features:self.n_features + prev] = prev_hard_chain[:prev]
            X_view = self._buf[:self.n_features + prev][None, :]
            if self.fitted[j]:
                p = self.classifiers[j].predict_proba(X_view)[0]
                p1 = float(p[1]) if len(p) == 2 else 0.5
            else:
                p1 = 0.5
            probs[label_idx] = p1
            prev_hard_chain[prev] = 1 if p1 >= 0.5 else 0
            prev += 1
        return probs


class BinaryRelevanceEnsemble(BaseClassifier):
    """
    Binary Relevance Ensemble with Oza Bagging.
    Optimized with sparse label tracking - only trains/predicts active labels.
    """
    def __init__(self, n_labels, n_estimators=3):
        super().__init__()
        self.classifier_type = "BR"
        self.n_labels = n_labels
        self.n_estimators = n_estimators
        self.classifiers = [
            [_make_online_binary_clf(i * 10_000 + j) for j in range(n_estimators)]
            for i in range(n_labels)
        ]
        self.fitted = np.zeros((n_labels, n_estimators), dtype=bool)
        # Sparse label tracking
        self.active_labels = set()

    def fit(self, X, Y):
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.int32)
        n = len(X_arr)
        # Pre-compute which labels have variance
        label_sums = Y_arr.sum(axis=0)
        trainable = np.where((label_sums > 0) & (label_sums < n))[0]
        self.active_labels = set(trainable.tolist())
        
        # Only train labels with variance (skip bootstrap uniqueness check)
        for i in trainable:
            yi = Y_arr[:, i]
            for j in range(self.n_estimators):
                idx = np.random.choice(n, size=n, replace=True)
                Xb, yb = X_arr[idx], yi[idx]
                # Bootstrap sample might still be constant - quick check
                if yb.sum() > 0 and yb.sum() < n:
                    self.classifiers[i][j].fit(Xb, yb)
                    self.fitted[i, j] = True

    def partial_fit(self, x, y):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(y, dtype=np.int32)
        
        # Fast path: check for new positive labels first
        new_positives = np.where(y_arr == 1)[0]
        for k in new_positives:
            if k not in self.active_labels:
                self.active_labels.add(k)
        
        # Only train active labels (iterate set directly)
        for i in self.active_labels:
            yi = int(y_arr[i])
            for j in range(self.n_estimators):
                k = np.random.poisson(1)  # Oza bagging
                for _ in range(k):
                    self.classifiers[i][j].partial_fit(x_arr, [yi], classes=[0, 1])
                    self.fitted[i, j] = True

    def predict(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.int32)
        # Only predict active labels (others default to 0)
        for i in self.active_labels:
            votes = 0
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    votes += int(self.classifiers[i][j].predict(x_arr)[0])
                    n_valid += 1
            if n_valid > 0 and votes > n_valid / 2:
                out[i] = 1
        return out.tolist()

    def predict_proba(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        out = np.full(self.n_labels, 0.5, dtype=np.float64)  # Default 0.5 for inactive
        # Only compute probabilities for active labels
        for i in self.active_labels:
            s = 0.0
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    try:
                        p = self.classifiers[i][j].predict_proba(x_arr)[0]
                        s += float(p[1]) if len(p) == 2 else 0.5
                        n_valid += 1
                    except:
                        pass
            if n_valid > 0:
                out[i] = s / n_valid
        return out.tolist()


class MLkNNClassifier(BaseClassifier):
    """
    Multi-Label k-Nearest Neighbors for online learning.
    Uses a sliding window buffer for streaming scenarios.
    """
    def __init__(self, n_labels, k=5, window_size=500):
        super().__init__()
        self.classifier_type = "MLkNN"
        self.n_labels = n_labels
        self.k = k
        self.window_size = window_size
        self.X_buffer = deque(maxlen=window_size)
        self.Y_buffer = deque(maxlen=window_size)
        self.nn_model = NearestNeighbors(n_neighbors=k, algorithm='ball_tree')
        self._fitted = False
        self._refit_interval = 50  # Refit every N samples
        self._samples_since_refit = 0

    def fit(self, X, Y):
        """Initial batch training."""
        for x, y in zip(X, Y):
            self.X_buffer.append(np.array(x))
            self.Y_buffer.append(np.array(y))
        if len(self.X_buffer) >= self.k:
            self.nn_model.fit(np.array(self.X_buffer))
            self._fitted = True

    def partial_fit(self, x, y):
        """Add new sample to buffer and refit periodically."""
        self.X_buffer.append(np.array(x))
        self.Y_buffer.append(np.array(y))
        self._samples_since_refit += 1
        # Refit periodically to balance speed vs recency
        if len(self.X_buffer) >= self.k and self._samples_since_refit >= self._refit_interval:
            self.nn_model.fit(np.array(self.X_buffer))
            self._fitted = True
            self._samples_since_refit = 0

    def predict(self, x):
        """Predict via majority vote of k neighbors."""
        if not self._fitted or len(self.X_buffer) < self.k:
            return [0] * self.n_labels
        x_arr = np.array(x).reshape(1, -1)
        _, indices = self.nn_model.kneighbors(x_arr)
        Y_arr = np.array(self.Y_buffer)
        neighbor_labels = Y_arr[indices[0]]
        # Majority vote per label
        return (np.mean(neighbor_labels, axis=0) >= 0.5).astype(int).tolist()

    def predict_proba(self, x):
        """Return label probabilities from neighbor votes."""
        if not self._fitted or len(self.X_buffer) < self.k:
            return [0.5] * self.n_labels
        x_arr = np.array(x).reshape(1, -1)
        _, indices = self.nn_model.kneighbors(x_arr)
        Y_arr = np.array(self.Y_buffer)
        neighbor_labels = Y_arr[indices[0]]
        return np.mean(neighbor_labels, axis=0).tolist()


class MLDynED:
    """
    Multi-Label Dynamic Ensemble Diversity (ML-DynED)
    
    Architecture composed of three interacting modules:
    1. Ensemble Pool (Base Learners) - Heterogeneous pool of MLHT, MLkNN, BR classifiers
    2. Drift Detection System - Hybrid: ADWIN on Hamming Loss + LD3 for correlation drift
    3. Dynamic Selector - ML-MMR based selection with dynamic λ
    """
    
    def __init__(self, n_labels, pool_size=50, active_size=10, 
                 lambda_init=1.0, lambda_delta=0.1, window_size=500):
        """
        Initialize ML-DynED.
        
        Args:
            n_labels: Number of labels in multi-label problem
            pool_size: Maximum size of classifier pool (recommended 50-100)
            active_size: Number of classifiers in active ensemble
            lambda_init: Initial λ parameter for ML-MMR
            lambda_delta: Step size for λ adjustment
            window_size: Window size for drift detection
        """
        self.n_labels = n_labels
        self.pool_size = pool_size
        self.active_size = active_size
        self.lambda_param = lambda_init
        self.lambda_delta = lambda_delta
        self.window_size = window_size
        
        # Initialize heterogeneous pool
        self.pool = self._initialize_heterogeneous_pool()
        self.active_ensemble = []
        
        # Hybrid Drift Detection: ADWIN on Hamming Loss + LD3
        self.adwin_hl = drift.ADWIN()  # Performance drift on Hamming Loss
        self.ld3 = LD3(window_size=window_size)  # Correlation drift
        
        # Drift recovery counter - prevents λ from recovering too quickly
        self._drift_recovery_counter = 0
        
        # LSH-based undersampler for class imbalance
        self.lsh_undersampler = LSHUndersampler()
        
        # Data window for training new classifiers
        self.data_window = deque(maxlen=window_size)
        
        # Performance tracking
        self.classifier_performance = {}  # Maps classifier id to recent Hamming Loss
        
        # Prediction history for behavioral similarity (prediction-based redundancy)
        self.pred_history = {}  # Maps classifier id to deque of recent predictions
        self.error_history = {}  # Maps classifier id to deque of recent error vectors
        self.history_size = 25  # Reduced for faster similarity computation
        
        # Cached similarity matrix for faster ML-MMR
        self._similarity_cache = {}  # (id1, id2) -> similarity
        self._cache_valid = False
        
        # Per-label adaptive thresholds (lower for multi-label with sparse labels)
        self.label_thresholds = [0.3] * n_labels  # Start with 0.3 (better for imbalanced)
        self.label_history = deque(maxlen=window_size)  # Recent true labels for threshold adaptation
        self.threshold_update_freq = 5000  # Update thresholds every K samples (less frequent = faster)
        self._sample_counter = 0
        
    def _initialize_heterogeneous_pool(self):
        """
        Initialize heterogeneous pool with mix of MLHT (speed/local adaptation),
        MLkNN (instance-based learning), and BR (robust voting).
        NOTE: RCC disabled for speed on high-label datasets. To re-enable, restore 
        the n_rcc section below.
        """
        pool = []
        
        # Type A: Multi-Label Hoeffding Trees (~50% of pool)
        n_mlht = int(self.pool_size * 0.5)
        for i in range(n_mlht):
            clf = MLHT(self.n_labels)
            clf.id = f"MLHT_{i}"
            pool.append(clf)
        
        # Type B: MLkNN classifiers (~30% of pool)
        n_knn = int(self.pool_size * 0.3)
        for i in range(n_knn):
            clf = MLkNNClassifier(self.n_labels, k=5, window_size=self.window_size)
            clf.id = f"MLkNN_{i}"
            pool.append(clf)
            
        # Type C: Randomized Classifier Chains - DISABLED for speed
        # n_rcc = int(self.pool_size * 0.2)
        # for i in range(n_rcc):
        #     clf = RandomizedClassifierChain(self.n_labels)
        #     clf.id = f"RCC_{i}"
        #     pool.append(clf)
            
        # Type D: Binary Relevance Ensembles (~20% of pool)
        n_br = self.pool_size - n_mlht - n_knn
        for i in range(n_br):
            clf = BinaryRelevanceEnsemble(self.n_labels)
            clf.id = f"BR_{i}"
            pool.append(clf)
            
        return pool
    
    def _hamming_loss(self, y_true, y_pred):
        """Calculate Hamming Loss between true and predicted labels."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        return np.mean(y_true != y_pred)
    
    def _relevance(self, classifier):
        """
        Calculate relevance (accuracy) of a classifier.
        Based on recent Hamming Loss performance.
        """
        clf_id = classifier.id
        if clf_id not in self.classifier_performance:
            return 0.5  # Default for new classifiers
        
        perf = self.classifier_performance[clf_id]
        if len(perf) == 0:
            return 0.5
        
        # Relevance = 1 - average Hamming Loss
        return 1.0 - np.mean(perf)
    
    def _similarity(self, clf1, clf2):
        """
        Calculate behavioral similarity between two classifiers (with caching).
        """
        id1, id2 = clf1.id, clf2.id
        
        # Check cache first
        cache_key = (min(id1, id2), max(id1, id2))  # Symmetric key
        if self._cache_valid and cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]
        
        # Use error vectors for similarity (emphasizes co-failures)
        hist1 = self.error_history.get(id1, [])
        hist2 = self.error_history.get(id2, [])
        
        # Need sufficient history for meaningful comparison
        if len(hist1) < 10 or len(hist2) < 10:
            sim = 0.3 if clf1.classifier_type == clf2.classifier_type else 0.1
            self._similarity_cache[cache_key] = sim
            return sim
        
        # Vectorized similarity computation
        min_len = min(len(hist1), len(hist2))
        arr1 = np.array(list(hist1)[-min_len:])
        arr2 = np.array(list(hist2)[-min_len:])
        
        # Mean Hamming distance (vectorized)
        mean_hamming_dist = np.mean(arr1 != arr2)
        sim = 1.0 - mean_hamming_dist
        
        self._similarity_cache[cache_key] = sim
        return sim
    
    def _ml_mmr_selection(self):
        """
        ML-MMR Selection Mechanism (optimized with pre-computed relevance)
        """
        # Pre-compute all relevances once
        relevances = {clf.id: self._relevance(clf) for clf in self.pool}
        
        # Invalidate similarity cache (will be rebuilt during selection)
        self._cache_valid = False
        self._similarity_cache.clear()
        
        selected = []
        candidates = list(self.pool)
        selected_ids = set()
        
        # Pre-compute similarity matrix for top candidates (by relevance)
        # Only compute for top 50% to save time
        candidates.sort(key=lambda c: relevances[c.id], reverse=True)
        top_candidates = candidates[:max(self.active_size * 2, len(candidates) // 2)]
        
        while len(selected) < self.active_size and len(candidates) > 0:
            best_score = -np.inf
            best_clf = None
            best_idx = -1
            
            for idx, clf in enumerate(candidates):
                rel = relevances[clf.id]
                
                # Calculate max similarity to already selected
                if len(selected) == 0:
                    max_sim = 0.0
                else:
                    # Only compute similarity to selected (not all)
                    max_sim = max(self._similarity(clf, s) for s in selected)
                
                score = self.lambda_param * rel - (1 - self.lambda_param) * max_sim
                
                if score > best_score:
                    best_score = score
                    best_clf = clf
                    best_idx = idx
                    
            if best_clf is not None:
                selected.append(best_clf)
                selected_ids.add(best_clf.id)
                candidates.pop(best_idx)  # Faster than remove()
        
        self._cache_valid = True
        return selected
    
    def _train_new_classifier(self, X, Y):
        """Train a new classifier on current window with LSH undersampling."""
        # Apply LSH-based undersampling to handle class imbalance
        #X_balanced, Y_balanced = self.lsh_undersampler.undersample(X, Y)
        
        # Randomly choose classifier type for diversity
        # NOTE: RCC disabled for speed on high-label datasets. To re-enable:
        # clf_type = np.random.choice(['MLHT', 'RCC', 'MLkNN', 'BR'], p=[0.3, 0.2, 0.3, 0.2])
        clf_type = np.random.choice(['MLHT', 'MLkNN', 'BR'], p=[0.5, 0.3, 0.2])
        
        if clf_type == 'MLHT':
            clf = MLHT(self.n_labels)
        elif clf_type == 'MLkNN':
            clf = MLkNNClassifier(self.n_labels, k=5, window_size=self.window_size)
        elif clf_type == 'RCC':
            clf = RandomizedClassifierChain(self.n_labels)
        else:
            clf = BinaryRelevanceEnsemble(self.n_labels)
            
        clf.id = f"{clf_type}_{len(self.pool)}"
        clf.fit(X, Y)
        
        return clf
    
    def predict(self, x):
        """
        Predict labels using probability aggregation from active ensemble.
        Uses per-label adaptive thresholds instead of fixed 0.5.
        Caches per-classifier probas for efficient use in learn_one.
        
        Args:
            x: Feature vector
            
        Returns:
            Predicted label vector
        """
        if len(self.active_ensemble) == 0:
            # Use all pool if no active ensemble yet
            ensemble = self.pool[:self.active_size]
        else:
            ensemble = self.active_ensemble
            
        # Collect probability estimates from ensemble (always cache for learn_one)
        proba_dict = {}  # clf.id -> proba array
        proba_list = []
        for clf in ensemble:
            try:
                proba = clf.predict_proba(x)
                proba_list.append(proba)
                proba_dict[clf.id] = np.array(proba)
            except:
                continue
        
        # Cache for learn_one
        self._cached_probas = proba_dict
                
        if len(proba_list) == 0:
            return [0] * self.n_labels
            
        # Average probabilities across ensemble (vectorized)
        proba_arr = np.array(proba_list)
        avg_proba = np.mean(proba_arr, axis=0)
        
        # Apply per-label thresholds (vectorized)
        thresholds = np.array(self.label_thresholds)
        predictions = (avg_proba >= thresholds).astype(int).tolist()
        
        return predictions
    
    def _update_thresholds(self):
        """
        Update per-label thresholds based on recent label prevalence.
        τ_l = mean(y_l) over recent window (prevalence threshold).
        """
        if len(self.label_history) < 50:
            return  # Need enough samples
        
        label_arr = np.array(list(self.label_history))
        for l in range(self.n_labels):
            # Prevalence threshold: τ_l = mean(y_l)
            prevalence = np.mean(label_arr[:, l])
            # Clamp to reasonable range [0.1, 0.8] - lower minimum for rare labels
            self.label_thresholds[l] = float(np.clip(prevalence, 0.1, 0.8))
    
    def _optimize_thresholds_f1(self):
        """
        Optimize per-label thresholds for F1 score (vectorized & fast).
        """
        if len(self.label_history) < 100:
            return
        
        # Use smaller sample for speed (200 instead of 1000)
        recent_samples = list(self.data_window)[-200:]
        if len(recent_samples) < 50:
            return
        
        X_recent = [s[0] for s in recent_samples]
        Y_recent = np.array([s[1] for s in recent_samples])
        n_samples = len(X_recent)
        
        # Get ensemble probabilities - use only 3 classifiers for speed
        ensemble = self.active_ensemble[:3] if len(self.active_ensemble) >= 3 else self.active_ensemble
        if len(ensemble) == 0:
            ensemble = self.pool[:3]
        
        # Batch probability computation
        proba_arr = np.zeros((n_samples, self.n_labels))
        for clf in ensemble:
            try:
                for i, x in enumerate(X_recent):
                    proba_arr[i] += np.array(clf.predict_proba(x))
            except:
                continue
        proba_arr /= len(ensemble)
        
        # Vectorized F1 calculation
        thresholds_arr = np.array(self.label_thresholds)
        
        def calc_micro_f1_fast(thresholds):
            preds = (proba_arr >= thresholds).astype(int)
            tp = np.sum((preds == 1) & (Y_recent == 1))
            fp = np.sum((preds == 1) & (Y_recent == 0))
            fn = np.sum((preds == 0) & (Y_recent == 1))
            if tp == 0:
                return 0.0
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            return 2 * precision * recall / (precision + recall)
        
        current_f1 = calc_micro_f1_fast(thresholds_arr)
        
        # Include lower thresholds for sparse multi-label datasets
        threshold_candidates = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        new_thresholds = thresholds_arr.copy()
        
        for l in range(self.n_labels):
            best_f1 = current_f1
            best_thresh = new_thresholds[l]
            
            for thresh in threshold_candidates:
                test_thresholds = new_thresholds.copy()
                test_thresholds[l] = thresh
                f1 = calc_micro_f1_fast(test_thresholds)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
            
            new_thresholds[l] = best_thresh
        
        if calc_micro_f1_fast(new_thresholds) >= current_f1:
            self.label_thresholds = new_thresholds.tolist()

    def learn_one(self, x, y, y_pred=None):
        # 1. Use provided prediction or compute it (which also caches)
        if y_pred is None:
            y_pred = self.predict(x)
        hl = self._hamming_loss(y, y_pred)
        
        # Track label history for threshold adaptation
        self.label_history.append(y)
        self._sample_counter += 1
        
        # Periodically update thresholds (F1-optimized)
        if self._sample_counter % self.threshold_update_freq == 0:
            self._optimize_thresholds_f1()
        
        # 2. Update performance/prediction history using SAMPLED tracking
        # Only track every 10th sample to reduce overhead by 90%
        y_arr = np.array(y)
        if self._sample_counter % 10 == 0:
            # Use cached probas if available, else compute
            cached = getattr(self, '_cached_probas', {})
            for clf in self.active_ensemble:
                try:
                    # Use cached proba to derive prediction (threshold at 0.5 for individual clf)
                    if clf.id in cached:
                        proba = cached[clf.id]
                        clf_pred = (proba >= 0.5).astype(int)
                    else:
                        clf_pred = np.array(clf.predict(x))
                    
                    # Vectorized Hamming Loss
                    clf_hl = np.mean(y_arr != clf_pred)
                    
                    # Performance history (Hamming Loss)
                    if clf.id not in self.classifier_performance:
                        self.classifier_performance[clf.id] = deque(maxlen=100)
                    self.classifier_performance[clf.id].append(clf_hl)
                    
                    # Error history (vectorized)
                    if clf.id not in self.error_history:
                        self.error_history[clf.id] = deque(maxlen=self.history_size)
                    self.error_history[clf.id].append((y_arr != clf_pred).astype(int).tolist())
                    
                except:
                    continue
        
        # Clear cache to free memory
        self._cached_probas = {}
        
        # 3. Update Hybrid Drift Detection
        # 3.1 Performance Drift: ADWIN on Hamming Loss
        self.adwin_hl.update(hl)
        
        # 3.2 Correlation Drift: LD3 on label dependencies - DISABLED for speed
        # self.ld3.update(y)
        
        # Store instance in window
        self.data_window.append((x, y))
        
        # 4. Check for DRIFT STATE: ADWIN only (LD3 disabled)
        drift_detected = self.adwin_hl.drift_detected  # or self.ld3.drift_detected
        
        if drift_detected:
            # DRIFT STATE: Reduce λ to increase diversity exploration
            self.lambda_param = max(0.0, self.lambda_param - self.lambda_delta)
            self._drift_recovery_counter = 200  # Stay in drift-recovery mode for 200 samples
            
            # Generate new classifier trained on current window with LSH undersampling
            if len(self.data_window) >= 50:
                X_window = [item[0] for item in self.data_window]
                Y_window = [item[1] for item in self.data_window]
                new_clf = self._train_new_classifier(X_window, Y_window)
                
                # Add to pool (remove oldest if full)
                if len(self.pool) >= self.pool_size:
                    # Remove least relevant classifier
                    self.pool.sort(key=lambda c: self._relevance(c))
                    self.pool.pop(0)
                self.pool.append(new_clf)
            
            # Re-run ML-MMR selection
            self.active_ensemble = self._ml_mmr_selection()
            
            # Reset LD3 reference - DISABLED
            # self.ld3.reset()
            
        else:
            # STABLE STATE: Slowly increase λ (favor accuracy)
            # Only recover λ after drift recovery period
            if not hasattr(self, '_drift_recovery_counter'):
                self._drift_recovery_counter = 0
            
            if self._drift_recovery_counter > 0:
                self._drift_recovery_counter -= 1
            else:
                # Very slow recovery: 0.0001 per sample (7000 samples to go from 0.3 to 1.0)
                self.lambda_param = min(1.0, self.lambda_param + self.lambda_delta * 0.001)
            
            # Train active ensemble incrementally
            for clf in self.active_ensemble:
                try:
                    clf.partial_fit(x, y)
                except:
                    continue
                    
            # Periodic selection update
            if np.random.random() < 0.01:  # 1% chance each iteration
                self.active_ensemble = self._ml_mmr_selection()
    
    def fit(self, X, Y):
        """
        Batch training on initial data.
        
        Args:
            X: List of feature vectors
            Y: List of label vectors
        """
        # Train all pool classifiers
        for clf in tqdm(self.pool, desc="   Training pool"):
            clf.fit(X, Y)
            
        # Initialize performance tracking with MINIMAL samples (10 instead of 100)
        # This is just for initial ML-MMR selection
        perf_samples = list(zip(X[-10:], Y[-10:]))
        for clf in self.pool:
            self.classifier_performance[clf.id] = deque(maxlen=100)
            for x, y in perf_samples:
                # Use simple predict (just binarize proba at 0.5) to avoid caching overhead
                proba = clf.predict_proba(x)
                pred = [1 if p >= 0.5 else 0 for p in proba]
                hl = self._hamming_loss(y, pred)
                self.classifier_performance[clf.id].append(hl)
                
        # Initial selection
        self.active_ensemble = self._ml_mmr_selection()
        
        # Fill data window and label history (sample every 10th to speed up)
        step = max(1, len(X) // self.window_size)
        for i in range(0, len(X), step):
            if len(self.data_window) >= self.window_size:
                break
            self.data_window.append((X[i], Y[i]))
            self.label_history.append(Y[i])
            # self.ld3.update(Y[i])  # LD3 disabled
        
        # Skip threshold optimization during fit (will be done during learn_one)
        # self._optimize_thresholds_f1()