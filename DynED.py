import os
os.environ["OMP_NUM_THREADS"] = "1"  # Prevent KMeans memory leak on Windows/MKL

import numpy as np
from collections import deque
from river import drift
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import hashlib
import warnings
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

# Suppress convergence warnings for SGDClassifier in online learning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


class LD3:
    """
    Label Dependency Drift Detector (LD3)

    Faithful implementation of Algorithm 1 from Gulcan & Can (2023),
    "Unsupervised concept drift detection for multi-label data streams."

    Pipeline per check:
      1. Maintain two windows W_new, W_old of predicted label vectors.
         When W_new is full, evicted elements flow into W_old.
      2. Compute co-occurrence matrices from each window (diagonal zeroed).
      3. Per-label local ranking (competition/min ranking for ties).
      4. Reciprocal Rank Fusion → global ranking per window (Eq. 2).
      5. WS coefficient between the two global rankings (Eq. 3).
      6. Accumulate WS values in W_corr; apply three-sigma rule to
         count anomalies.  If count > L → drift.
      7. On drift, clear all three windows.

    Uses *predicted* labels (unsupervised).  Complexity per check: O(w·n²)
    where w = window size, n = number of labels.
    """

    def __init__(self, window_size=500, t=3.0, L=5, check_interval=50):
        """
        Args:
            window_size: Size of W_new and W_old (w in the paper)
            t: Standard deviation multiplier for three sigma rule
            L: Anomaly count threshold before drift is declared
            check_interval: Run full drift check every N samples
        """
        self.window_size = window_size
        self.t = t
        self.L = L
        self.check_interval = check_interval

        self.w_new = deque(maxlen=window_size)
        self.w_old = deque(maxlen=window_size)
        self.w_corr = deque(maxlen=window_size)

        self.drift_detected = False
        self._samples_since_check = 0

    # ------------------------------------------------------------------
    # Core computational steps
    # ------------------------------------------------------------------

    def _compute_cooccurrence(self, window):
        """Co-occurrence matrix with diagonal zeroed (Alg. 1, lines 10-11)."""
        Y = np.array(list(window), dtype=np.float64)
        M = Y.T @ Y
        np.fill_diagonal(M, 0.0)
        return M

    def _local_rankings(self, M):
        """
        Per-label local ranking using competition (min) ranking.
        Returns (n, n) matrix: rankings[i, j] = rank of label j in
        label i's local ranking (1 = most co-occurring).
        """
        n = M.shape[0]
        rankings = np.empty((n, n), dtype=np.float64)
        for i in range(n):
            row = M[i].copy()
            row[i] = -np.inf                       # exclude self
            order = np.argsort(-row)                # descending
            sorted_vals = row[order]
            # Competition ranking: ties share the lowest (best) rank
            ranks_at_pos = np.empty(n, dtype=np.float64)
            ranks_at_pos[0] = 1.0
            for j in range(1, n):
                if sorted_vals[j] == sorted_vals[j - 1]:
                    ranks_at_pos[j] = ranks_at_pos[j - 1]
                else:
                    ranks_at_pos[j] = float(j + 1)
            # Scatter back to original label order
            ranks = np.empty(n, dtype=np.float64)
            ranks[order] = ranks_at_pos
            rankings[i] = ranks
        return rankings

    def _reciprocal_rank_fusion(self, local_ranks):
        """
        Eq. 2: r_i = 1 / Σ_{j≠i} (1 / local_ranks[j, i])
        Lower r_i ⇒ more influential label.
        """
        inv_ranks = 1.0 / local_ranks               # (n, n)
        col_sums = np.sum(inv_ranks, axis=0)         # sum each column
        diag = np.diag(inv_ranks)                    # self-contribution
        global_scores = 1.0 / (col_sums - diag)      # exclude self
        return global_scores

    def _global_ranking_positions(self, global_scores):
        """Convert global scores to rank positions (1 = most influential)."""
        order = np.argsort(global_scores)            # ascending
        positions = np.empty(len(global_scores), dtype=np.float64)
        positions[order] = np.arange(1, len(global_scores) + 1, dtype=np.float64)
        return positions

    def _ws_coefficient(self, R_new, R_old):
        """
        Eq. 3 – weighted Spearman (WS) coefficient.
        Returns value in [-1, 1];  1 = identical rankings.
        """
        n = len(R_new)
        if n <= 1:
            return 1.0
        weights = np.power(2.0, -R_new)
        diffs = np.abs(R_new - R_old)
        max_dists = np.maximum(np.abs(1.0 - R_new), np.abs(float(n) - R_new))
        max_dists = np.maximum(max_dists, 1e-10)     # avoid div-by-zero
        C = 1.0 - np.sum(weights * diffs / max_dists)
        return float(C)

    def _count_anomalies(self):
        """Three-sigma rule (left-tailed): count values < μ − t·σ."""
        if len(self.w_corr) < 10:
            return 0
        values = np.array(self.w_corr)
        mu = np.mean(values)
        sigma = np.std(values)
        if sigma < 1e-10:
            return 0
        threshold = mu - self.t * sigma
        return int(np.sum(values < threshold))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, y_pred):
        """
        Feed one predicted label vector.

        Windows are always updated; the expensive drift computation
        only runs every *check_interval* samples.
        """
        # Alg. 1, line 3: insert into W_new; capture evicted element
        evicted = None
        if len(self.w_new) == self.window_size:
            evicted = self.w_new[0]
        self.w_new.append(list(y_pred))

        # Alg. 1, line 4: evicted element flows into W_old
        if evicted is not None:
            self.w_old.append(evicted)

        # Periodic full check for efficiency
        self._samples_since_check += 1
        if self._samples_since_check < self.check_interval:
            return
        self._samples_since_check = 0

        # Alg. 1, line 5: both windows must be full
        if len(self.w_new) < self.window_size or len(self.w_old) < self.window_size:
            return

        # --- expensive section (runs every check_interval samples) ---

        # Co-occurrence matrices  (lines 10-11)
        M_new = self._compute_cooccurrence(self.w_new)
        M_old = self._compute_cooccurrence(self.w_old)

        # Local rankings → reciprocal rank fusion → global ranking positions
        R_new = self._global_ranking_positions(
            self._reciprocal_rank_fusion(self._local_rankings(M_new)))
        R_old = self._global_ranking_positions(
            self._reciprocal_rank_fusion(self._local_rankings(M_old)))

        # WS coefficient  (line 14)
        C = self._ws_coefficient(R_new, R_old)
        self.w_corr.append(C)

        # Three-sigma rule + anomaly count  (lines 17-19)
        anomaly_count = self._count_anomalies()

        if anomaly_count > self.L:
            self.drift_detected = True
            # Alg. 1, line 19: clear all windows on drift
            self.w_new.clear()
            self.w_old.clear()
            self.w_corr.clear()
        else:
            self.drift_detected = False

    def reset(self):
        """Reset all windows."""
        self.w_new.clear()
        self.w_old.clear()
        self.w_corr.clear()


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
        y_arr = np.array(y, dtype=np.float64)
        # Pad or truncate to match hash dimension
        if len(y_arr) < self.n_hash_bits:
            y_arr = np.pad(y_arr, (0, self.n_hash_bits - len(y_arr)))
        else:
            y_arr = y_arr[:self.n_hash_bits]
        projection = np.dot(self.hash_functions[table_idx], y_arr)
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
        # Vectorized hashing: single matrix multiply instead of per-instance loop
        Y_arr = np.array(Y, dtype=np.float64)
        n_labels = Y_arr.shape[1]
        if n_labels < self.n_hash_bits:
            Y_padded = np.pad(Y_arr, ((0, 0), (0, self.n_hash_bits - n_labels)))
        else:
            Y_padded = Y_arr[:, :self.n_hash_bits]
        hash_matrix = np.array(self.hash_functions)  # (n_hash_tables, n_hash_bits)
        bucket_bits = (Y_padded @ hash_matrix.T > 0).astype(np.int8)  # (n_samples, n_hash_tables)

        buckets = {}
        for i, row in enumerate(bucket_bits):
            key = tuple(row)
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

    def predict_batch(self, X):
        """Predict labels for a batch. Default: per-sample loop (override for speed)."""
        return np.array([self.predict(x) for x in X])

    def predict_proba_batch(self, X):
        """Predict probabilities for a batch. Default: per-sample loop (override for speed)."""
        return np.array([self.predict_proba(x) for x in X])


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
        probs = np.zeros(self.n_labels, dtype=np.float64)  # Default 0.0 for inactive
        # Only compute probabilities for active labels
        for k in self.active_labels:
            if self.fitted[k]:
                try:
                    p = self.classifiers[k].predict_proba(x_arr)[0]
                    probs[k] = float(p[1]) if len(p) == 2 else 0.0
                except:
                    pass
        return probs

    def predict_batch(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        out = np.zeros((len(X_arr), self.n_labels), dtype=np.int32)
        for k in self.active_labels:
            if self.fitted[k]:
                out[:, k] = self.classifiers[k].predict(X_arr)
        return out

    def predict_proba_batch(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        probs = np.zeros((len(X_arr), self.n_labels), dtype=np.float64)
        for k in self.active_labels:
            if self.fitted[k]:
                try:
                    p = self.classifiers[k].predict_proba(X_arr)
                    probs[:, k] = p[:, 1] if p.shape[1] == 2 else 0.0
                except:
                    pass
        return probs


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
        probs = [0.0] * self.n_labels
        prev_hard_chain = np.zeros(self.n_labels, dtype=int)
        prev = 0
        for j in range(self.n_labels):
            label_idx = int(self.chain_order[j])
            if prev > 0:
                self._buf[self.n_features:self.n_features + prev] = prev_hard_chain[:prev]
            X_view = self._buf[:self.n_features + prev][None, :]
            if self.fitted[j]:
                p = self.classifiers[j].predict_proba(X_view)[0]
                p1 = float(p[1]) if len(p) == 2 else 0.0
            else:
                p1 = 0.0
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
        out = np.zeros(self.n_labels, dtype=np.float64)  # Default 0.0 for inactive
        # Only compute probabilities for active labels
        for i in self.active_labels:
            s = 0.0
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    try:
                        p = self.classifiers[i][j].predict_proba(x_arr)[0]
                        s += float(p[1]) if len(p) == 2 else 0.0
                        n_valid += 1
                    except:
                        pass
            if n_valid > 0:
                out[i] = s / n_valid
        return out

    def predict_batch(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n = len(X_arr)
        out = np.zeros((n, self.n_labels), dtype=np.int32)
        for i in self.active_labels:
            votes = np.zeros(n, dtype=np.int32)
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    votes += self.classifiers[i][j].predict(X_arr).astype(np.int32)
                    n_valid += 1
            if n_valid > 0:
                out[:, i] = (votes > n_valid / 2).astype(np.int32)
        return out

    def predict_proba_batch(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n = len(X_arr)
        out = np.zeros((n, self.n_labels), dtype=np.float64)
        for i in self.active_labels:
            s = np.zeros(n, dtype=np.float64)
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    try:
                        p = self.classifiers[i][j].predict_proba(X_arr)
                        s += p[:, 1] if p.shape[1] == 2 else 0.0
                        n_valid += 1
                    except:
                        pass
            if n_valid > 0:
                out[:, i] = s / n_valid
        return out


class MLkNNClassifier(BaseClassifier):
    """
    Multi-Label k-Nearest Neighbors for online learning.
    Uses a sliding window buffer for streaming scenarios.
    """
class MLSAkNNClassifier(BaseClassifier):
    """
    Wrapper for MLSAkNN for ensemble compatibility.
    """
    def __init__(self, n_labels, max_window_size=500, min_window_size=50, penalty=1.0, reduction_ratio=0.5, metric='subset_accuracy', k_history_size=100):
        super().__init__()
        self.classifier_type = "MLSAkNN"
        self.n_labels = n_labels
        from MLSAkNN import MLSAkNN
        self.model = MLSAkNN(
            max_window_size=max_window_size,
            min_window_size=min_window_size,
            penalty=penalty,
            reduction_ratio=reduction_ratio,
            metric=metric,
            k_history_size=k_history_size
        )

    def fit(self, X, Y):
        for x, y in zip(X, Y):
            self.model.partial_fit(x, y)

    def partial_fit(self, x, y):
        self.model.partial_fit(x, y)

    def predict(self, x):
        return self.model.predict(x)

    def predict_proba(self, x):
        return np.asarray(self.model.predict_proba(x), dtype=np.float64)


class MLDynED:
    """
    Multi-Label Dynamic Ensemble Diversity (ML-DynED)
    
    Architecture composed of three interacting modules:
    1. Ensemble Pool (Base Learners) - Heterogeneous pool of MLHT and MLSAkNN classifiers
    2. Drift Detection System - Hybrid: ADWIN on F1 Loss + LD3 for label correlation drift
    3. Dynamic Selector - ML-MMR based selection with dynamic λ
    """
    
    def __init__(self, n_labels, pool_size=50, active_size=10,
                 lambda_init=1.0, lambda_delta=0.1, window_size=500,
                 theta=500, fbeta=0.5):
        """
        Initialize ML-DynED.

        Args:
            n_labels: Number of labels in multi-label problem
            pool_size: Maximum size of classifier pool (recommended 50-100)
            active_size: Number of classifiers in active ensemble
            lambda_init: Initial λ parameter for ML-MMR
            lambda_delta: Step size for λ adjustment
            window_size: Window size for drift detection
            theta: Number of samples between λ updates and re-selection (Algorithm 1, line 10)
            fbeta: β for F-beta threshold objective. β=1 → F1 (recall-precision balance),
                β=0.5 → precision weighted 2x (recommended), β<0.5 → more precision bias.
        """
        self.n_labels = n_labels
        self.pool_size = pool_size
        self.active_size = active_size
        self.lambda_param = lambda_init
        self.lambda_delta = lambda_delta
        self.window_size = window_size
        self.theta = theta
        self.fbeta = fbeta

        # Initialize heterogeneous pool
        self.pool = self._initialize_heterogeneous_pool()
        self.active_ensemble = []

        # Drift Detection: ADWIN on per-sample F1 loss + LD3 on label correlations
        self.adwin = drift.ADWIN()
        self.ld3 = LD3(window_size=window_size, t=3.0, L=5,
                       check_interval=max(50, window_size // 10))

        # λ dynamics: track accuracy at last θ checkpoint (Algorithm 1, lines 10-16)
        self._acc_at_last_theta = None  # Subset accuracy at last checkpoint
        self._acc_running_sum = 0.0     # Running sum of subset accuracy since last checkpoint
        self._acc_running_count = 0     # Count since last checkpoint
        self._new_component_added = False  # Flag for triggering re-selection

        # LSH-based undersampler for class imbalance
        self.lsh_undersampler = LSHUndersampler()
        
        # Data window for training new classifiers
        self.data_window = deque(maxlen=window_size)
        
        # Performance tracking
        self.classifier_performance = {}  # Maps classifier id to recent subset accuracy
        
        # Prediction history for behavioral similarity (prediction-based redundancy)
        self.pred_history = {}  # Maps classifier id to deque of recent predictions
        self.error_history = {}  # Maps classifier id to deque of recent error vectors
        self.history_size = 25  # Reduced for faster similarity computation
        
        # Cached similarity matrix for faster ML-MMR
        self._similarity_cache = {}  # (id1, id2) -> similarity
        self._cache_valid = False
        
        # Per-label adaptive thresholds — start at 0.5 (natural decision boundary)
        self.label_thresholds = [0.5] * n_labels
        self.label_history = deque(maxlen=window_size)  # Recent true labels for threshold adaptation
        self.threshold_update_freq = max(500, window_size * 2)  # Update thresholds less frequently
        self._sample_counter = 0
        
    def _initialize_heterogeneous_pool(self):
        """
        Initialize heterogeneous pool with two genuinely diverse algorithm families:
        - MLHT (linear SGD-based Binary Relevance) for speed and local adaptation
        - MLSAkNN (self-adjusting kNN) for instance-based learning with adaptive k,
          punitive removal, per-label enabling, and self-adjusting window
        """
        pool = []

        # Type A: Multi-Label Hoeffding Trees (~50% of pool)
        n_mlht = int(self.pool_size * 0.5)
        for i in range(n_mlht):
            clf = MLHT(self.n_labels)
            clf.id = f"MLHT_{i}"
            pool.append(clf)

        # Type B: MLSAkNN classifiers (~50% of pool)
        n_knn = self.pool_size - n_mlht
        for i in range(n_knn):
            clf = MLSAkNNClassifier(self.n_labels, max_window_size=self.window_size)
            clf.id = f"MLSAkNN_{i}"
            pool.append(clf)

        return pool
    
    def _example_f1(self, y_true, y_pred):
        """Per-example F1: 2*|y_true ∩ y_pred| / (|y_true| + |y_pred|)."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        total = np.sum(y_true == 1) + np.sum(y_pred == 1)
        if total == 0:
            return 1.0
        return float(2 * tp / total)

    def _relevance(self, classifier):
        """
        Calculate relevance of a classifier.
        Based on recent example-based F1 score.
        """
        clf_id = classifier.id
        if clf_id not in self.classifier_performance:
            return 0.5  # Default for new classifiers

        perf = self.classifier_performance[clf_id]
        if len(perf) == 0:
            return 0.5

        return np.mean(perf)
    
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
    
    def _compute_prediction_errors(self):
        """
        Compute prediction error vectors for all pool classifiers on the
        sliding window (Algorithm 2, line 5).

        Returns:
            dict mapping classifier id -> error vector (1-D array of floats)
        """
        if len(self.data_window) == 0:
            return {}

        # Sub-sample window for speed (up to 20 instances)
        window = list(self.data_window)
        if len(window) > 20:
            indices = np.linspace(0, len(window) - 1, 20, dtype=int)
            window = [window[i] for i in indices]

        # Pre-extract arrays to avoid repeated conversion
        X_win = np.asarray([item[0] for item in window], dtype=np.float64)
        Y_win = np.array([item[1] for item in window])

        error_vectors = {}
        for clf in self.pool:
            try:
                preds = clf.predict_batch(X_win)
                errors = np.mean(preds != Y_win, axis=1)
            except Exception:
                errors = np.ones(len(window))
            error_vectors[clf.id] = errors
        return error_vectors

    def _cluster_and_select_candidates(self, cls_s=None):
        """
        Algorithm 2 lines 5-8: Cluster pool components into 2 groups by
        prediction error using K-means, then select top cls_s from each
        cluster by accuracy.

        Args:
            cls_s: Number of components to select from each cluster.
                   Defaults to active_size.

        Returns:
            candidates: list of classifiers (up to 2 * cls_s)
            rest: list of remaining classifiers
        """
        if cls_s is None:
            cls_s = self.active_size

        error_vectors = self._compute_prediction_errors()

        # If not enough classifiers or no window data, fall back to full pool
        if len(error_vectors) < 4:
            return list(self.pool), []

        # Build error matrix (rows = classifiers, cols = per-sample errors)
        clf_order = [clf for clf in self.pool if clf.id in error_vectors]
        error_matrix = np.array([error_vectors[clf.id] for clf in clf_order])

        # K-means with k=2 (paper uses two clusters)
        kmeans = KMeans(n_clusters=2, n_init=3, max_iter=50, random_state=0)
        labels = kmeans.fit_predict(error_matrix)

        # Pre-compute relevances for ranking within clusters
        relevances = {clf.id: self._relevance(clf) for clf in clf_order}

        candidates = []
        rest = []
        for cluster_id in range(2):
            cluster_clfs = [clf for clf, lab in zip(clf_order, labels) if lab == cluster_id]
            # Sort by accuracy (relevance) descending
            cluster_clfs.sort(key=lambda c: relevances[c.id], reverse=True)
            # Select top cls_s from this cluster
            candidates.extend(cluster_clfs[:cls_s])
            rest.extend(cluster_clfs[cls_s:])

        return candidates, rest

    def _ml_mmr_selection(self):
        """
        ML-MMR Selection Mechanism (Algorithm 2, lines 9-10).
        First clusters pool by prediction error, selects candidates from
        each cluster, then applies MMR on the candidate set.
        """
        # Step 1: Cluster & select candidates (Algorithm 2, lines 5-8)
        candidates, rest = self._cluster_and_select_candidates()

        # Step 2: Pre-compute relevances for candidates
        relevances = {clf.id: self._relevance(clf) for clf in candidates}

        # Invalidate similarity cache
        self._cache_valid = False
        self._similarity_cache.clear()

        # Step 3: Greedy MMR on candidate set (Eq. 2)
        selected = []

        while len(selected) < self.active_size and len(candidates) > 0:
            best_score = -np.inf
            best_idx = -1

            for idx, clf in enumerate(candidates):
                rel = relevances[clf.id]

                if len(selected) == 0:
                    max_sim = 0.0
                else:
                    max_sim = max(self._similarity(clf, s) for s in selected)

                score = self.lambda_param * rel - (1 - self.lambda_param) * max_sim

                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx >= 0:
                selected.append(candidates.pop(best_idx))
            else:
                break

        # Remaining candidates + rest go back to reserve pool (Algorithm 2, line 10)
        # (pool already contains them, so nothing to move)

        self._cache_valid = True
        return selected
    
    def _train_new_classifier(self, X, Y):
        """Train a new classifier on the current drift-recovery window."""
        # Randomly choose classifier type for diversity (50/50 MLHT/MLSAkNN)
        clf_type = np.random.choice(['MLHT', 'MLSAkNN'], p=[0.5, 0.5])

        if clf_type == 'MLHT':
            clf = MLHT(self.n_labels)
        else:
            clf = MLSAkNNClassifier(self.n_labels, max_window_size=self.window_size)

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

        # Pre-convert x once (classifiers' np.asarray will be a no-op)
        x_arr = np.asarray(x, dtype=np.float64)

        # Collect probability estimates from ensemble (always cache for learn_one)
        proba_dict = {}  # clf.id -> proba array
        proba_list = []
        for clf in ensemble:
            try:
                proba = clf.predict_proba(x_arr)
                proba_list.append(proba)
                proba_dict[clf.id] = proba  # already numpy from predict_proba
            except:
                continue

        # Cache for learn_one
        self._cached_probas = proba_dict

        if len(proba_list) == 0:
            return [0] * self.n_labels

        # Average probabilities across ensemble (vectorized)
        proba_arr = np.stack(proba_list)
        avg_proba = np.mean(proba_arr, axis=0)
        
        # Apply per-label thresholds (vectorized)
        thresholds = np.array(self.label_thresholds)
        predictions = (avg_proba >= thresholds).astype(int).tolist()
        
        return predictions
    
    def _optimize_thresholds(self):
        """
        Optimize thresholds using F-beta as the objective:
            F_β = (1 + β²) · precision · recall / (β² · precision + recall)

        β < 1 weights precision higher than recall; default β=0.5 → precision 2× recall.
        Global threshold search, then per-label refinement for labels with
        enough support.
        """
        if len(self.label_history) < 100:
            return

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

        X_arr = np.asarray(X_recent, dtype=np.float64)
        proba_arr = np.zeros((n_samples, self.n_labels))
        for clf in ensemble:
            try:
                proba_arr += clf.predict_proba_batch(X_arr)
            except:
                continue
        proba_arr /= len(ensemble)

        beta = self.fbeta
        beta_sq = beta * beta

        def calc_objective(thresholds):
            preds = (proba_arr >= thresholds).astype(int)
            tp = np.sum((preds == 1) & (Y_recent == 1))
            fp = np.sum((preds == 1) & (Y_recent == 0))
            fn = np.sum((preds == 0) & (Y_recent == 1))
            if tp == 0:
                return 0.0
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            denom = beta_sq * precision + recall
            if denom == 0:
                return 0.0
            return (1.0 + beta_sq) * precision * recall / denom

        # Step 1: Find best global threshold (floor raised for precision bias)
        global_candidates = np.arange(0.3, 0.85, 0.05)
        best_score = -1.0
        best_global_thresh = 0.5
        for t in global_candidates:
            score = calc_objective(np.full(self.n_labels, t))
            if score > best_score:
                best_score = score
                best_global_thresh = t

        new_thresholds = np.full(self.n_labels, best_global_thresh)

        # Step 2: Per-label refinement only for labels with enough support
        if self.n_labels <= 50:
            refine_candidates = np.array([0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
            label_support = Y_recent.sum(axis=0)
            for l in range(self.n_labels):
                if label_support[l] < 5:
                    continue
                current_score = calc_objective(new_thresholds)
                for thresh in refine_candidates:
                    test_thresholds = new_thresholds.copy()
                    test_thresholds[l] = thresh
                    score = calc_objective(test_thresholds)
                    if score > current_score:
                        current_score = score
                        new_thresholds[l] = thresh

        current_thresholds = np.array(self.label_thresholds)
        if calc_objective(new_thresholds) >= calc_objective(current_thresholds):
            self.label_thresholds = new_thresholds.tolist()

    def learn_one(self, x, y, y_pred=None):
        # 1. Use provided prediction or compute it (which also caches)
        if y_pred is None:
            y_pred = self.predict(x)

        # Compute per-sample F1 (used for both ADWIN and λ dynamics)
        y_t = np.array(y)
        y_p = np.array(y_pred)
        tp = np.sum((y_t == 1) & (y_p == 1))
        fp = np.sum((y_t == 0) & (y_p == 1))
        fn = np.sum((y_t == 1) & (y_p == 0))
        if (tp + fp + fn) == 0:
            sample_f1 = 1.0  # No positive labels and no positive predictions — perfect
        else:
            sample_f1 = (2 * tp) / (2 * tp + fp + fn)

        # Track label history for threshold adaptation
        self.label_history.append(y)
        self._sample_counter += 1

        # Periodically update thresholds (F1-optimized)
        if self._sample_counter % self.threshold_update_freq == 0:
            self._optimize_thresholds()

        # 2. Update performance/prediction history using SAMPLED tracking
        # Only track every 10th sample to reduce overhead by 90%
        if self._sample_counter % 10 == 0:
            cached = getattr(self, '_cached_probas', {})
            for clf in self.active_ensemble:
                try:
                    if clf.id in cached:
                        proba = cached[clf.id]
                        clf_pred = (proba >= 0.5).astype(int)
                    else:
                        clf_pred = np.array(clf.predict(x))

                    clf_sa = self._example_f1(y_t, clf_pred)

                    if clf.id not in self.classifier_performance:
                        self.classifier_performance[clf.id] = deque(maxlen=100)
                    self.classifier_performance[clf.id].append(clf_sa)

                    if clf.id not in self.error_history:
                        self.error_history[clf.id] = deque(maxlen=self.history_size)
                    self.error_history[clf.id].append((y_t != clf_pred).astype(int).tolist())
                except:
                    continue

        # Clear cache to free memory
        self._cached_probas = {}

        # 3. Update Drift Detection (ADWIN on per-sample F1 loss + LD3 on label correlations)
        self.adwin.update(1.0 - sample_f1)  # type: ignore[arg-type]
        self.ld3.update(y_pred)  # LD3 uses predicted labels (unsupervised)

        # Store instance in window
        self.data_window.append((x, y))

        # 4. Accumulate F1 for λ dynamics (Algorithm 1, lines 10-16)
        self._acc_running_sum += sample_f1
        self._acc_running_count += 1

        # 5. Check for drift: ADWIN (loss-based) OR LD3 (label correlation-based)
        drift_detected = self.adwin.drift_detected or self.ld3.drift_detected
        if self.ld3.drift_detected:
            self.ld3.drift_detected = False  # Reset after consuming
        if drift_detected:
            if len(self.data_window) >= 50:
                X_window = [item[0] for item in self.data_window]
                Y_window = [item[1] for item in self.data_window]
                new_clf = self._train_new_classifier(X_window, Y_window)

                # Add to pool (remove least relevant if full)
                if len(self.pool) >= self.pool_size:
                    self.pool.sort(key=lambda c: self._relevance(c))
                    self.pool.pop(0)
                self.pool.append(new_clf)
                self._new_component_added = True

        # 6. Every θ samples OR when a new component was added:
        #    update λ based on intensity of accuracy change, then re-select (Algorithm 1, lines 10-18)
        if self._acc_running_count >= self.theta or self._new_component_added:
            current_acc = self._acc_running_sum / self._acc_running_count

            if self._acc_at_last_theta is not None:
                # I = intensity of accuracy change (Algorithm 1, line 11)
                intensity = current_acc - self._acc_at_last_theta
                if intensity >= 0:
                    # Accuracy improving or stable → increase λ (favor relevance)
                    self.lambda_param = min(1.0, self.lambda_param + self.lambda_delta)
                else:
                    # Accuracy declining → decrease λ (favor diversity)
                    self.lambda_param = max(0.0, self.lambda_param - self.lambda_delta)

            self._acc_at_last_theta = current_acc
            self._acc_running_sum = 0.0
            self._acc_running_count = 0
            self._new_component_added = False

            # Re-select active ensemble (Algorithm 2)
            self.active_ensemble = self._ml_mmr_selection()

        # 7. Train active ensemble incrementally (Algorithm 1, line 6)
        for clf in self.active_ensemble:
            try:
                clf.partial_fit(x, y)
            except:
                continue
    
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
                pred = (np.asarray(proba) >= 0.5).astype(int)
                sa = self._example_f1(y, pred)
                self.classifier_performance[clf.id].append(sa)
                
        # Initial selection
        self.active_ensemble = self._ml_mmr_selection()
        
        # Fill data window and label history (sample every 10th to speed up)
        step = max(1, len(X) // self.window_size)
        for i in range(0, len(X), step):
            if len(self.data_window) >= self.window_size:
                break
            self.data_window.append((X[i], Y[i]))
            self.label_history.append(Y[i])
        
        # Optimize thresholds on training data so we start with good thresholds
        self._optimize_thresholds()