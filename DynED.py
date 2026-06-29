import os
os.environ["OMP_NUM_THREADS"] = "1"  # Prevent KMeans memory leak on Windows/MKL

import numpy as np
from collections import deque, defaultdict
from river import drift
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def _safe_divide(numer, denom):
    numer = np.asarray(numer, dtype=float)
    denom = np.asarray(denom, dtype=float)
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom != 0)


def _example_counts(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp, fp, fn


def _normalize_indices(indices):
    if indices is None:
        return None
    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("Component indices must be a 1D sequence.")
    return arr


def _project_by_indices(values, indices):
    if indices is None:
        return values

    arr = np.asarray(values)
    if arr.ndim == 1:
        return arr[indices]
    if arr.ndim == 2:
        return arr[:, indices]
    raise ValueError("Expected a 1D sample or 2D batch.")


def _expand_by_indices(values, indices, n_labels, fill_value=0, dtype=None):
    if indices is None:
        return values

    arr = np.asarray(values, dtype=dtype)
    out_dtype = arr.dtype if dtype is None else dtype
    if arr.ndim == 1:
        out = np.full(int(n_labels), fill_value, dtype=out_dtype)
        out[indices] = arr
        return out
    if arr.ndim == 2:
        out = np.full((arr.shape[0], int(n_labels)), fill_value, dtype=out_dtype)
        out[:, indices] = arr
        return out
    raise ValueError("Expected a 1D prediction or 2D prediction batch.")


def _coverage_mask(indices, n_labels):
    mask = np.zeros(int(n_labels), dtype=bool)
    if indices is None:
        mask[:] = True
    else:
        mask[indices] = True
    return mask


class LSHUndersampler:
    def __init__(self, n_hash_tables=5, n_hash_bits=8):
        self.n_hash_tables = n_hash_tables
        self.n_hash_bits = n_hash_bits
        self.hash_functions = self._generate_hash_functions()
        
    def _generate_hash_functions(self):
        return [np.random.randn(self.n_hash_bits) for _ in range(self.n_hash_tables)]
    
    def _hash_label_vector(self, y, table_idx):
        y_arr = np.array(y, dtype=np.float64)
        if len(y_arr) < self.n_hash_bits:
            y_arr = np.pad(y_arr, (0, self.n_hash_bits - len(y_arr)))
        else:
            y_arr = y_arr[:self.n_hash_bits]
        projection = np.dot(self.hash_functions[table_idx], y_arr)
        return int(projection > 0)
    
    def _get_bucket_key(self, y):
        keys = [self._hash_label_vector(y, i) for i in range(self.n_hash_tables)]
        return tuple(keys)
    
    def undersample(self, X, Y, target_ratio=0.5):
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
        
        bucket_sizes = [len(b) for b in buckets.values()]
        median_size = int(np.median(bucket_sizes))
        
        selected_indices = []
        for key, indices in buckets.items():
            if len(indices) > median_size:
                n_samples = max(median_size, int(len(indices) * target_ratio))
                selected = np.random.choice(indices, size=min(n_samples, len(indices)), replace=False)
                selected_indices.extend(selected)
            else:
                selected_indices.extend(indices)
        
        return [X[i] for i in selected_indices], [Y[i] for i in selected_indices]


class BaseClassifier:
    def __init__(self, n_labels=None, feature_indices=None, label_indices=None,
                 global_n_labels=None):
        self.classifier_type = "base"
        self.id: str = ""
        self.feature_indices = _normalize_indices(feature_indices)
        self.label_indices = _normalize_indices(label_indices)
        if global_n_labels is None:
            global_n_labels = n_labels
        self.global_n_labels = None if global_n_labels is None else int(global_n_labels)
        self.n_labels = 0 if n_labels is None else int(n_labels)

    def _local_label_count(self, n_labels):
        if self.label_indices is not None:
            return int(len(self.label_indices))
        if n_labels is None:
            return 0
        return int(n_labels)

    def _global_label_count(self):
        if self.global_n_labels is not None:
            return self.global_n_labels
        if self.label_indices is None:
            return int(getattr(self, "n_labels", 0))
        if len(self.label_indices) == 0:
            return 0
        return int(np.max(self.label_indices) + 1)

    def project_features(self, x_or_X):
        return _project_by_indices(x_or_X, self.feature_indices)

    def project_labels(self, y_or_Y):
        return _project_by_indices(y_or_Y, self.label_indices)

    def expand_labels(self, pred_or_proba, fill_value=0, dtype=None):
        return _expand_by_indices(
            pred_or_proba,
            self.label_indices,
            self._global_label_count(),
            fill_value=fill_value,
            dtype=dtype
        )

    def label_coverage_mask(self):
        return _coverage_mask(self.label_indices, self._global_label_count())

    def fit(self, X, Y):
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError

    def predict_proba(self, x):
        raise NotImplementedError

    def partial_fit(self, x, y):
        raise NotImplementedError

    def predict_batch(self, X):
        return np.array([self.predict(x) for x in X])

    def predict_proba_batch(self, X):
        return np.array([self.predict_proba(x) for x in X])


def _make_online_binary_clf(random_state: int = 0) -> SGDClassifier:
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
    def __init__(self, n_labels, feature_indices=None, label_indices=None,
                 global_n_labels=None):
        super().__init__(n_labels, feature_indices, label_indices, global_n_labels)
        self.classifier_type = "MLHT"
        self.classifiers = [_make_online_binary_clf(i) for i in range(self.n_labels)]
        self.fitted = np.zeros(self.n_labels, dtype=bool)
        self.active_labels = set()  # Labels seen with y=1 at least once
        self._x_buf = None  # Reusable buffer for input

    def fit(self, X, Y):
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
        Y_arr = np.asarray(self.project_labels(Y), dtype=np.int32)
        label_sums = Y_arr.sum(axis=0)
        n_samples = Y_arr.shape[0]
        trainable = np.where((label_sums > 0) & (label_sums < n_samples))[0]
        self.active_labels = set(trainable.tolist())
        
        for k in trainable:
            yk = Y_arr[:, k]
            self.classifiers[k].fit(X_arr, yk)
            self.fitted[k] = True

    def partial_fit(self, x, y):
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(self.project_labels(y), dtype=np.int32)
        
        new_positives = np.where(y_arr == 1)[0]
        for k in new_positives:
            if k not in self.active_labels:
                self.active_labels.add(k)
        
        for k in self.active_labels:
            self.classifiers[k].partial_fit(x_arr, [int(y_arr[k])], classes=[0, 1])
            self.fitted[k] = True

    def predict(self, x):
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.int32)
        for k in self.active_labels:
            if self.fitted[k]:
                out[k] = int(self.classifiers[k].predict(x_arr)[0])
        return out.tolist()

    def predict_proba(self, x):
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        probs = np.zeros(self.n_labels, dtype=np.float64)  # Default 0.0 for inactive
        for k in self.active_labels:
            if self.fitted[k]:
                try:
                    p = self.classifiers[k].predict_proba(x_arr)[0]
                    probs[k] = float(p[1]) if len(p) == 2 else 0.0
                except Exception as exc:
                    warnings.warn(f"MLHT label {k} predict_proba failed: {exc}",
                                  RuntimeWarning)
        return probs

    def predict_batch(self, X):
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
        out = np.zeros((len(X_arr), self.n_labels), dtype=np.int32)
        for k in self.active_labels:
            if self.fitted[k]:
                out[:, k] = self.classifiers[k].predict(X_arr)
        return out

    def predict_proba_batch(self, X):
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
        probs = np.zeros((len(X_arr), self.n_labels), dtype=np.float64)
        for k in self.active_labels:
            if self.fitted[k]:
                try:
                    p = self.classifiers[k].predict_proba(X_arr)
                    probs[:, k] = p[:, 1] if p.shape[1] == 2 else 0.0
                except Exception as exc:
                    warnings.warn(f"MLHT label {k} batch predict_proba failed: {exc}",
                                  RuntimeWarning)
        return probs


class RandomizedClassifierChain(BaseClassifier):
    def __init__(self, n_labels, feature_indices=None, label_indices=None,
                 global_n_labels=None):
        super().__init__(n_labels, feature_indices, label_indices, global_n_labels)
        self.classifier_type = "RCC"
        self.chain_order = np.random.permutation(self.n_labels)
        self.classifiers = [_make_online_binary_clf(10_000 + i) for i in range(self.n_labels)]
        self.fitted = [False] * self.n_labels
        self.n_features: int = 0
        self._buf: np.ndarray = np.empty(0, dtype=float)

    def _ensure_buf(self, x_1d):
        if self.n_features == 0:
            self.n_features = int(x_1d.shape[0])
            self._buf = np.empty(self.n_features + self.n_labels - 1, dtype=float)

    def fit(self, X, Y):
        X_arr = np.asarray(self.project_features(X), dtype=float)
        Y_arr = np.asarray(self.project_labels(Y), dtype=int)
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
        x_1d = np.asarray(self.project_features(x), dtype=float).ravel()
        y_arr = np.asarray(self.project_labels(y), dtype=int).ravel()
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
        x_1d = np.asarray(self.project_features(x), dtype=float).ravel()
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
        return np.asarray(preds, dtype=np.int32)

    def predict_proba(self, x):
        x_1d = np.asarray(self.project_features(x), dtype=float).ravel()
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
        return np.asarray(probs, dtype=np.float64)


class BinaryRelevanceEnsemble(BaseClassifier):
    def __init__(self, n_labels, n_estimators=3, feature_indices=None,
                 label_indices=None, global_n_labels=None):
        super().__init__(n_labels, feature_indices, label_indices, global_n_labels)
        self.classifier_type = "BR"
        self.n_estimators = n_estimators
        self.classifiers = [
            [_make_online_binary_clf(i * 10_000 + j) for j in range(n_estimators)]
            for i in range(self.n_labels)
        ]
        self.fitted = np.zeros((self.n_labels, n_estimators), dtype=bool)
        self.active_labels = set()

    def fit(self, X, Y):
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
        Y_arr = np.asarray(self.project_labels(Y), dtype=np.int32)
        n = len(X_arr)
        label_sums = Y_arr.sum(axis=0)
        trainable = np.where((label_sums > 0) & (label_sums < n))[0]
        self.active_labels = set(trainable.tolist())
        
        for i in trainable:
            yi = Y_arr[:, i]
            for j in range(self.n_estimators):
                idx = np.random.choice(n, size=n, replace=True)
                Xb, yb = X_arr[idx], yi[idx]
                if yb.sum() > 0 and yb.sum() < n:
                    self.classifiers[i][j].fit(Xb, yb)
                    self.fitted[i, j] = True

    def partial_fit(self, x, y):
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(self.project_labels(y), dtype=np.int32)
        
        new_positives = np.where(y_arr == 1)[0]
        for k in new_positives:
            if k not in self.active_labels:
                self.active_labels.add(k)
        
        for i in self.active_labels:
            yi = int(y_arr[i])
            for j in range(self.n_estimators):
                k = np.random.poisson(1)  # Oza bagging
                for _ in range(k):
                    self.classifiers[i][j].partial_fit(x_arr, [yi], classes=[0, 1])
                    self.fitted[i, j] = True

    def predict(self, x):
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.int32)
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
        x_arr = np.asarray(self.project_features(x), dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.float64)  # Default 0.0 for inactive
        for i in self.active_labels:
            s = 0.0
            n_valid = 0
            for j in range(self.n_estimators):
                if self.fitted[i, j]:
                    try:
                        p = self.classifiers[i][j].predict_proba(x_arr)[0]
                        s += float(p[1]) if len(p) == 2 else 0.0
                        n_valid += 1
                    except Exception as exc:
                        warnings.warn(
                            f"BR label {i} estimator {j} predict_proba failed: {exc}",
                            RuntimeWarning
                        )
            if n_valid > 0:
                out[i] = s / n_valid
        return out

    def predict_batch(self, X):
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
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
        X_arr = np.asarray(self.project_features(X), dtype=np.float64)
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
                    except Exception as exc:
                        warnings.warn(
                            f"BR label {i} estimator {j} batch predict_proba failed: {exc}",
                            RuntimeWarning
                        )
            if n_valid > 0:
                out[:, i] = s / n_valid
        return out


class MLkNNClassifier(BaseClassifier):
    pass
class MLSAkNNClassifier(BaseClassifier):
    def __init__(self, n_labels, max_window_size=500, min_window_size=50,
                 penalty=1.0, reduction_ratio=0.5, metric='subset_accuracy',
                 k_history_size=100, feature_indices=None, label_indices=None,
                 global_n_labels=None):
        super().__init__(n_labels, feature_indices, label_indices, global_n_labels)
        self.classifier_type = "MLSAkNN"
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
            self.model.partial_fit(self.project_features(x), self.project_labels(y))

    def partial_fit(self, x, y):
        self.model.partial_fit(self.project_features(x), self.project_labels(y))

    def predict(self, x):
        pred = self.model.predict(self.project_features(x))
        return pred

    def predict_proba(self, x):
        proba = np.asarray(self.model.predict_proba(self.project_features(x)), dtype=np.float64)
        return proba


class MLDynED:
    
    def __init__(self, n_labels, pool_size=50, active_size=10,
                 lambda_init=.6, lambda_delta=0.1, window_size=500,
                 theta=500, fbeta=0.5, use_feature_label_subspaces=True,
                 min_label_coverage=2, feature_subspace_ratio=0.7,
                 error_similarity_weight=0.6, feature_overlap_weight=0.2,
                 label_overlap_weight=0.2,
                 ensure_precision_family_coverage=True,
                 label_cluster_ratio=0.10,
                 min_label_clusters=2,
                 use_label_groups=True,
                 use_feature_overlap_similarity=True,
                 use_label_overlap_similarity=True,
                 use_label_coverage_constraint=True,
                 use_component_adwin=False):
        self.n_labels = n_labels
        self.pool_size = pool_size
        self.active_size = active_size
        self.lambda_param = lambda_init
        self.lambda_delta = lambda_delta
        self.window_size = window_size
        self.theta = theta
        self.fbeta = fbeta
        self.use_feature_label_subspaces = use_feature_label_subspaces
        self.use_label_groups = use_label_groups
        self.min_label_coverage = max(1, int(min_label_coverage))
        self.feature_subspace_ratio = feature_subspace_ratio
        self.error_similarity_weight = error_similarity_weight
        self.feature_overlap_weight = feature_overlap_weight
        self.label_overlap_weight = label_overlap_weight
        self.ensure_precision_family_coverage = ensure_precision_family_coverage
        self.label_cluster_ratio = max(0.0, float(label_cluster_ratio))
        self.min_label_clusters = max(1, int(min_label_clusters))
        self.use_feature_overlap_similarity = use_feature_overlap_similarity
        self.use_label_overlap_similarity = use_label_overlap_similarity
        self.use_label_coverage_constraint = use_label_coverage_constraint
        self.use_component_adwin = use_component_adwin
        self.n_features = None
        self.data_window = deque(maxlen=window_size)
        self.label_history = deque(maxlen=window_size)  # Recent true labels for threshold adaptation

        self.pool = self._initialize_heterogeneous_pool()
        self.active_ensemble = []
        self.precision_knn = None

        self.adwin = drift.ADWIN()

        self._acc_at_last_theta = None  # Subset accuracy at last checkpoint
        self._acc_running_sum = 0.0     # Running sum of subset accuracy since last checkpoint
        self._acc_running_count = 0     # Count since last checkpoint
        self._new_component_added = False  # Flag for triggering re-selection

        self.lsh_undersampler = LSHUndersampler()
        
        self.classifier_performance = {}  # Maps classifier id to recent example F1
        self.classifier_precision_performance = {}
        self.precision_knn = self._get_precision_knn()
        
        self.pred_history = {}  # Maps classifier id to deque of recent predictions
        self.error_history = {}  # Maps classifier id to deque of recent error vectors
        self.history_size = 25  # Reduced for faster similarity computation
        
        self._similarity_cache = {}  # (id1, id2) -> similarity
        self._cache_valid = False
        
        self.label_thresholds = [0.5] * n_labels
        self.threshold_update_freq = max(500, window_size * 2)  # Update thresholds less frequently
        self._sample_counter = 0

        self.label_positive_counts = np.zeros(n_labels, dtype=np.float64)
        self.label_observation_count = 0
        self.precision_mode_min_samples = 30
        self.precision_mode_history_size = 200
        self.precision_mode_history = defaultdict(
            lambda: deque(maxlen=self.precision_mode_history_size))
        self.precision_mode_recall_history = defaultdict(
            lambda: deque(maxlen=self.precision_mode_history_size))

    def _component_subspaces_enabled(self):
        return bool(self.use_feature_label_subspaces)

    def _warn_component_failure(self, action, classifier, exc):
        warnings.warn(
            f"{action} failed for {getattr(classifier, 'id', '<unknown>')}: {exc}",
            RuntimeWarning
        )

    def _feature_subspaces_enabled(self):
        return bool(self.use_feature_label_subspaces)

    def _label_subspaces_enabled(self):
        return bool(self.use_feature_label_subspaces and self.use_label_groups)

    def _infer_n_features(self, X):
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            return int(X_arr.shape[0])
        if X_arr.ndim >= 2:
            return int(X_arr.shape[1])
        return None

    def _update_n_features(self, X):
        n_features = self._infer_n_features(X)
        if n_features is not None:
            self.n_features = n_features
        return self.n_features

    def _component_n_labels(self, label_indices):
        if label_indices is None:
            return self.n_labels
        return int(len(label_indices))

    def _component_feature_view(self, classifier, x_or_X):
        return _project_by_indices(x_or_X, classifier.feature_indices)

    def _component_label_view(self, classifier, y_or_Y):
        return _project_by_indices(y_or_Y, classifier.label_indices)

    def _with_projected_component_data(self, classifier, method_name, x_or_X, y_or_Y):
        x_view = self._component_feature_view(classifier, x_or_X)
        y_view = self._component_label_view(classifier, y_or_Y)
        feature_indices = classifier.feature_indices
        label_indices = classifier.label_indices
        classifier.feature_indices = None
        classifier.label_indices = None
        try:
            return getattr(classifier, method_name)(x_view, y_view)
        finally:
            classifier.feature_indices = feature_indices
            classifier.label_indices = label_indices

    def _fit_component(self, classifier, X, Y):
        return self._with_projected_component_data(classifier, 'fit', X, Y)

    def _partial_fit_component(self, classifier, x, y):
        return self._with_projected_component_data(classifier, 'partial_fit', x, y)

    def _with_projected_component_features(self, classifier, method_name, x_or_X):
        x_view = self._component_feature_view(classifier, x_or_X)
        feature_indices = classifier.feature_indices
        label_indices = classifier.label_indices
        classifier.feature_indices = None
        classifier.label_indices = None
        try:
            return getattr(classifier, method_name)(x_view)
        finally:
            classifier.feature_indices = feature_indices
            classifier.label_indices = label_indices

    def _expand_component_output(self, classifier, values, fill_value=0.0,
                                 dtype=np.float64):
        arr = np.asarray(values, dtype=dtype)
        label_indices = classifier.label_indices
        if label_indices is None:
            expected = self.n_labels
            if arr.ndim in (1, 2) and arr.shape[-1] != expected:
                raise ValueError(
                    f"{classifier.id} returned {arr.shape[-1]} labels; expected {expected}."
                )
            return arr

        label_indices = np.asarray(label_indices, dtype=np.int64)
        local_size = len(label_indices)
        if arr.ndim not in (1, 2):
            raise ValueError("Expected a 1D or 2D component output.")
        if arr.shape[-1] != local_size:
            raise ValueError(
                f"{classifier.id} returned {arr.shape[-1]} labels; expected "
                f"{local_size} local labels."
            )
        return _expand_by_indices(
            arr,
            label_indices,
            self.n_labels,
            fill_value=fill_value,
            dtype=dtype
        )

    def _component_predict_global(self, classifier, x):
        local_pred = self._with_projected_component_features(
            classifier, 'predict', x
        )
        global_pred = self._expand_component_output(
            classifier,
            np.asarray(local_pred, dtype=np.int32).ravel(),
            fill_value=0,
            dtype=np.int32
        )
        return global_pred, self._component_label_mask(classifier)

    def _component_predict_batch_global(self, classifier, X):
        local_pred = self._with_projected_component_features(
            classifier, 'predict_batch', X
        )
        global_pred = self._expand_component_output(
            classifier,
            local_pred,
            fill_value=0,
            dtype=np.int32
        )
        if global_pred.ndim != 2:
            raise ValueError(f"{classifier.id} batch predictions must be 2D.")
        return global_pred, self._component_label_mask(classifier)

    def _component_predict_proba_global(self, classifier, x):
        local_proba = self._with_projected_component_features(
            classifier, 'predict_proba', x
        )
        global_proba = self._expand_component_output(
            classifier,
            np.asarray(local_proba, dtype=np.float64).ravel(),
            fill_value=0.0,
            dtype=np.float64
        )
        return global_proba, self._component_label_mask(classifier)

    def _component_predict_proba_batch_global(self, classifier, X):
        local_proba = self._with_projected_component_features(
            classifier, 'predict_proba_batch', X
        )
        global_proba = self._expand_component_output(
            classifier,
            local_proba,
            fill_value=0.0,
            dtype=np.float64
        )
        if global_proba.ndim != 2:
            raise ValueError(f"{classifier.id} batch probabilities must be 2D.")
        return global_proba, self._component_label_mask(classifier)

    def _label_group_count_for_components(self, n_components):
        if self.n_labels == 0:
            return 0
        if n_components is not None and int(n_components) <= 0:
            return 0

        max_groups = self.n_labels
        if n_components is not None:
            max_groups = min(max_groups, max(1, int(n_components)))
        min_groups = min(self.min_label_clusters, max_groups)
        target = max(min_groups, int(np.ceil(self.n_labels * self.label_cluster_ratio)))
        return int(np.clip(target, 1, max_groups))

    def _initial_label_subspaces(self, n_components):
        if not self._label_subspaces_enabled():
            return [None] * n_components

        n_groups = self._label_group_count_for_components(n_components)
        groups = self._generate_label_groups(n_groups=n_groups)
        if not groups:
            return [None] * n_components

        return [
            np.asarray(groups[i % len(groups)], dtype=np.int64)
            for i in range(n_components)
        ]

    def _label_coverage_counts(self):
        counts = np.zeros(self.n_labels, dtype=np.int32)
        for clf in getattr(self, 'pool', []):
            mask = self._component_label_mask(clf)
            counts += mask.astype(np.int32)
        return counts

    def _choose_label_indices_for_new_component(self):
        if not self._label_subspaces_enabled():
            return None

        n_groups = self._label_group_count_for_components(max(1, self.pool_size))
        groups = self._generate_label_groups(n_groups=n_groups)
        if not groups:
            return None

        coverage = self._label_coverage_counts()

        def group_score(group):
            group = np.asarray(group, dtype=np.int64)
            group_coverage = coverage[group]
            return (
                float(np.min(group_coverage)),
                float(np.mean(group_coverage)),
                int(len(group))
            )

        return np.asarray(min(groups, key=group_score), dtype=np.int64)

    def _choose_feature_indices(self):
        if not self._feature_subspaces_enabled() or self.n_features is None:
            return None

        n_features = int(self.n_features)
        if n_features <= 0:
            return None

        ratio = float(np.clip(self.feature_subspace_ratio, 0.5, 0.8))
        subspace_size = int(round(n_features * ratio))
        subspace_size = int(np.clip(subspace_size, 1, n_features))
        if subspace_size >= n_features:
            return np.arange(n_features, dtype=np.int64)

        return np.sort(
            np.random.choice(n_features, size=subspace_size, replace=False)
        ).astype(np.int64)

    def _assign_missing_feature_subspaces(self, classifiers=None):
        if not self._feature_subspaces_enabled() or self.n_features is None:
            return

        if classifiers is None:
            classifiers = self.pool

        for clf in classifiers:
            if clf.feature_indices is None:
                clf.feature_indices = self._choose_feature_indices()

    def _initialize_heterogeneous_pool(self):
        pool = []
        label_subspaces = self._initial_label_subspaces(self.pool_size)

        for i in range(self.pool_size):
            label_indices = label_subspaces[len(pool)]
            clf = self._make_knn_classifier(
                i,
                feature_indices=self._choose_feature_indices(),
                label_indices=label_indices
            )
            clf.id = f"MLSAkNN_{i}"
            pool.append(clf)

        return pool

    def _make_knn_classifier(self, idx, feature_indices=None, label_indices=None):
        window_options = [
            self.window_size,
            max(50, int(self.window_size * 0.75)),
            max(50, int(self.window_size * 0.60)),
            max(50, int(self.window_size * 0.50)),
            max(50, int(self.window_size * 0.35)),
        ]
        penalties = [1.0, 0.75, 1.1, 1.25, 1.5]
        reductions = [0.5, 0.65, 0.6, 0.75, 0.5]
        metrics = [
            'subset_accuracy',
            'hamming_score',
            'subset_accuracy',
            'hamming_score',
            'subset_accuracy'
        ]
        k_histories = [100, 75, 125, 150, 50]

        cfg_idx = idx % len(window_options)
        max_window_size = int(window_options[cfg_idx])
        min_window_size = min(50, max(10, max_window_size // 2))

        return MLSAkNNClassifier(
            self._component_n_labels(label_indices),
            max_window_size=max_window_size,
            min_window_size=min_window_size,
            penalty=penalties[cfg_idx],
            reduction_ratio=reductions[cfg_idx],
            metric=metrics[cfg_idx],
            k_history_size=k_histories[cfg_idx],
            feature_indices=feature_indices,
            label_indices=label_indices,
            global_n_labels=self.n_labels
        )

    def _get_precision_knn(self):
        knn_candidates = [clf for clf in self.pool if clf.classifier_type == 'MLSAkNN']
        if not knn_candidates:
            return None

        current = getattr(self, 'precision_knn', None)
        if current in knn_candidates:
            return current

        return max(knn_candidates, key=self._precision_relevance)
    
    def _example_f1(self, y_true, y_pred):
        tp, fp, fn = _example_counts(y_true, y_pred)
        return 1.0 if tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))

    def _example_precision(self, y_true, y_pred):
        tp, fp, _ = _example_counts(y_true, y_pred)
        return 0.0 if tp + fp == 0 else float(tp / (tp + fp))

    def _example_recall(self, y_true, y_pred):
        tp, _, fn = _example_counts(y_true, y_pred)
        return 0.0 if tp + fn == 0 else float(tp / (tp + fn))

    def _component_metric_views(self, classifier, y_true, y_pred):
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        label_indices = classifier.label_indices
        if label_indices is None:
            return y_true_arr, y_pred_arr

        label_indices = np.asarray(label_indices, dtype=np.int64)
        y_true_view = y_true_arr[label_indices]
        if y_pred_arr.shape[0] == self.n_labels:
            y_pred_view = y_pred_arr[label_indices]
        else:
            y_pred_view = y_pred_arr
        return y_true_view, y_pred_view

    def _component_example_f1(self, classifier, y_true, y_pred):
        y_true_view, y_pred_view = self._component_metric_views(classifier, y_true, y_pred)
        return self._example_f1(y_true_view, y_pred_view)

    def _component_example_precision(self, classifier, y_true, y_pred):
        y_true_view, y_pred_view = self._component_metric_views(classifier, y_true, y_pred)
        return self._example_precision(y_true_view, y_pred_view)

    def _component_error_vector(self, classifier, y_true, y_pred):
        y_true_view, y_pred_view = self._component_metric_views(classifier, y_true, y_pred)
        errors = (y_true_view != y_pred_view).astype(np.int32)
        if classifier.label_indices is None:
            return errors

        out = np.zeros(self.n_labels, dtype=np.int32)
        out[np.asarray(classifier.label_indices, dtype=np.int64)] = errors
        return out

    def _update_label_stats(self, y):
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 1:
            self.label_positive_counts += y_arr
            self.label_observation_count += 1
        else:
            self.label_positive_counts += y_arr.sum(axis=0)
            self.label_observation_count += y_arr.shape[0]

    def _label_priors(self):
        if self.label_observation_count <= 0:
            return np.full(self.n_labels, 1.0 / max(1, self.n_labels), dtype=np.float64)
        return (self.label_positive_counts + 1.0) / (self.label_observation_count + 2.0)

    def _recent_label_matrix(self):
        if len(self.data_window) > 0:
            labels = [item[1] for item in self.data_window]
        else:
            labels = list(self.label_history)

        if len(labels) == 0:
            return np.empty((0, self.n_labels), dtype=np.int32)

        Y = np.asarray(labels, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y.reshape(1, -1)

        if Y.shape[1] != self.n_labels:
            aligned = np.zeros((Y.shape[0], self.n_labels), dtype=np.float64)
            n_cols = min(Y.shape[1], self.n_labels)
            aligned[:, :n_cols] = Y[:, :n_cols]
            Y = aligned

        return (Y > 0).astype(np.int32)

    def _compute_label_similarity_matrix(self, Y_recent=None):
        if self.n_labels == 0:
            return np.zeros((0, 0), dtype=np.float64)

        if Y_recent is None:
            Y_recent = self._recent_label_matrix()

        Y = np.asarray(Y_recent, dtype=np.float64)
        if Y.size == 0:
            return np.eye(self.n_labels, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y.reshape(1, -1)

        if Y.shape[1] != self.n_labels:
            aligned = np.zeros((Y.shape[0], self.n_labels), dtype=np.float64)
            n_cols = min(Y.shape[1], self.n_labels)
            aligned[:, :n_cols] = Y[:, :n_cols]
            Y = aligned

        cooccurrence = Y.T @ Y
        positive_counts = np.diag(cooccurrence)
        union = positive_counts[:, None] + positive_counts[None, :] - cooccurrence
        similarity = _safe_divide(cooccurrence, union)
        np.fill_diagonal(similarity, 1.0)
        return np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)

    def _balanced_label_groups(self, n_groups):
        labels = np.arange(self.n_labels, dtype=np.int64)
        return [
            group.astype(np.int64)
            for group in np.array_split(labels, n_groups)
            if len(group) > 0
        ]

    def _ensure_label_group_coverage(self, groups):
        covered = set()
        for group in groups:
            covered.update(int(label_idx) for label_idx in group)

        missing = [label_idx for label_idx in range(self.n_labels) if label_idx not in covered]
        if missing:
            groups = list(groups)
            for label_idx in missing:
                groups.append(np.array([label_idx], dtype=np.int64))
        return groups

    def _generate_label_groups(self, n_groups=None, min_history=None, random_state=0):
        if self.n_labels == 0:
            return []

        if n_groups is None:
            n_groups = min(self.active_size, self.n_labels)
        n_groups = int(np.clip(n_groups, 1, self.n_labels))

        Y_recent = self._recent_label_matrix()
        if min_history is None:
            min_history = max(5, min(25, 2 * n_groups))

        if Y_recent.shape[0] < min_history or n_groups == 1:
            groups = self._balanced_label_groups(n_groups)
            return self._ensure_label_group_coverage(groups)

        similarity = self._compute_label_similarity_matrix(Y_recent)

        try:
            kmeans = KMeans(n_clusters=n_groups, n_init=3, max_iter=50,
                            random_state=random_state)
            cluster_ids = kmeans.fit_predict(similarity)
        except Exception as exc:
            warnings.warn(f"Falling back to balanced label groups: {exc}", RuntimeWarning)
            groups = self._balanced_label_groups(n_groups)
            return self._ensure_label_group_coverage(groups)

        groups = []
        for cluster_id in range(n_groups):
            group = np.flatnonzero(cluster_ids == cluster_id).astype(np.int64)
            if len(group) > 0:
                groups.append(group)

        # KMeans partitions observed labels, but keep a guard so rare labels are never lost.
        groups = self._ensure_label_group_coverage(groups)
        groups.sort(key=lambda group: int(group[0]) if len(group) > 0 else self.n_labels)
        return groups

    def _relevance(self, classifier):
        return np.mean(self.classifier_performance.get(classifier.id, [0.5]))

    def _precision_relevance(self, classifier):
        clf_id = classifier.id
        if clf_id not in self.classifier_precision_performance:
            return self._relevance(classifier)

        perf = self.classifier_precision_performance[clf_id]
        if len(perf) == 0:
            return self._relevance(classifier)

        return np.mean(perf)

    def _full_or_index_mask(self, indices, universe_size):
        if universe_size is None:
            if indices is None:
                return np.ones(0, dtype=bool)
            indices_arr = np.asarray(indices, dtype=np.int64)
            if len(indices_arr) == 0:
                return np.zeros(0, dtype=bool)
            universe_size = int(np.max(indices_arr) + 1)

        mask = np.zeros(int(universe_size), dtype=bool)
        if indices is None:
            mask[:] = True
        else:
            mask[np.asarray(indices, dtype=np.int64)] = True
        return mask

    def _mask_jaccard(self, mask1, mask2):
        mask1 = np.asarray(mask1, dtype=bool)
        mask2 = np.asarray(mask2, dtype=bool)
        if mask1.shape[0] != mask2.shape[0]:
            n = max(mask1.shape[0], mask2.shape[0])
            padded1 = np.zeros(n, dtype=bool)
            padded2 = np.zeros(n, dtype=bool)
            padded1[:mask1.shape[0]] = mask1
            padded2[:mask2.shape[0]] = mask2
            mask1, mask2 = padded1, padded2

        union = np.sum(mask1 | mask2)
        if union == 0:
            return 1.0
        return float(np.sum(mask1 & mask2) / union)

    def _component_feature_mask(self, classifier):
        universe_size = self.n_features
        if universe_size is None and classifier.feature_indices is not None:
            universe_size = int(np.max(classifier.feature_indices) + 1)
        return self._full_or_index_mask(classifier.feature_indices, universe_size)

    def _component_label_mask(self, classifier):
        return self._full_or_index_mask(classifier.label_indices, self.n_labels)

    def _component_feature_overlap(self, clf1, clf2):
        if self.n_features is None and (
            clf1.feature_indices is None or clf2.feature_indices is None
        ):
            if clf1.feature_indices is None and clf2.feature_indices is None:
                return 1.0
            known = (
                clf2.feature_indices if clf1.feature_indices is None
                else clf1.feature_indices
            )
            if known is None or len(known) == 0:
                return 1.0
            universe_size = int(np.max(known) + 1)
            mask1 = self._full_or_index_mask(clf1.feature_indices, universe_size)
            mask2 = self._full_or_index_mask(clf2.feature_indices, universe_size)
            return self._mask_jaccard(mask1, mask2)

        return self._mask_jaccard(
            self._component_feature_mask(clf1),
            self._component_feature_mask(clf2)
        )

    def _component_label_overlap(self, clf1, clf2):
        return self._mask_jaccard(
            self._component_label_mask(clf1),
            self._component_label_mask(clf2)
        )

    def _coerce_error_history_array(self, hist, min_len):
        arr = np.asarray(list(hist)[-min_len:], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(min_len, -1)
        return arr

    def _recent_error_similarity(self, clf1, clf2):
        hist1 = self.error_history.get(clf1.id, [])
        hist2 = self.error_history.get(clf2.id, [])

        if len(hist1) < 10 or len(hist2) < 10:
            return 0.3 if clf1.classifier_type == clf2.classifier_type else 0.1

        min_len = min(len(hist1), len(hist2))
        arr1 = self._coerce_error_history_array(hist1, min_len)
        arr2 = self._coerce_error_history_array(hist2, min_len)

        n_cols = max(arr1.shape[1], arr2.shape[1], self.n_labels)
        if arr1.shape[1] != n_cols:
            padded = np.zeros((arr1.shape[0], n_cols), dtype=arr1.dtype)
            padded[:, :arr1.shape[1]] = arr1
            arr1 = padded
        if arr2.shape[1] != n_cols:
            padded = np.zeros((arr2.shape[0], n_cols), dtype=arr2.dtype)
            padded[:, :arr2.shape[1]] = arr2
            arr2 = padded

        shared_labels = self._component_label_mask(clf1) & self._component_label_mask(clf2)
        if shared_labels.shape[0] != n_cols:
            padded = np.zeros(n_cols, dtype=bool)
            padded[:min(shared_labels.shape[0], n_cols)] = shared_labels[:n_cols]
            shared_labels = padded

        if not np.any(shared_labels):
            return 0.0

        mean_hamming_dist = np.mean(arr1[:, shared_labels] != arr2[:, shared_labels])
        return float(np.clip(1.0 - mean_hamming_dist, 0.0, 1.0))

    def _similarity_weights(self):
        weights = np.array([
            self.error_similarity_weight,
            self.feature_overlap_weight if self.use_feature_overlap_similarity else 0.0,
            self.label_overlap_weight if self.use_label_overlap_similarity else 0.0
        ], dtype=np.float64)
        weights = np.maximum(weights, 0.0)
        total = float(np.sum(weights))
        if total == 0.0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return weights / total

    def _similarity(self, clf1, clf2):
        id1, id2 = clf1.id, clf2.id
        
        cache_key = (min(id1, id2), max(id1, id2))  # Symmetric key
        if self._cache_valid and cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]

        error_sim = self._recent_error_similarity(clf1, clf2)
        feature_overlap = self._component_feature_overlap(clf1, clf2)
        label_overlap = self._component_label_overlap(clf1, clf2)
        weights = self._similarity_weights()
        sim = float(np.dot(weights, [error_sim, feature_overlap, label_overlap]))
        sim = float(np.clip(sim, 0.0, 1.0))

        self._similarity_cache[cache_key] = sim
        return sim
    
    def _compute_prediction_errors(self):
        if len(self.data_window) == 0:
            return {}

        window = list(self.data_window)
        if len(window) > 20:
            indices = np.linspace(0, len(window) - 1, 20, dtype=int)
            window = [window[i] for i in indices]

        X_win = np.asarray([item[0] for item in window], dtype=np.float64)
        Y_win = np.array([item[1] for item in window])

        error_vectors = {}
        for clf in self.pool:
            try:
                preds_arr, coverage = self._component_predict_batch_global(clf, X_win)
                errors = np.zeros((len(window), self.n_labels), dtype=np.int32)
                errors[:, coverage] = (
                    preds_arr[:, coverage] != Y_win[:, coverage]
                ).astype(np.int32)
            except Exception as exc:
                self._warn_component_failure("Prediction-error computation", clf, exc)
                errors = np.ones((len(window), self.n_labels), dtype=np.int32)
            error_vectors[clf.id] = errors.reshape(-1)
        return error_vectors

    def _cluster_and_select_candidates(self, cls_s=None):
        if cls_s is None:
            cls_s = self.active_size

        error_vectors = self._compute_prediction_errors()

        if len(error_vectors) < 4:
            return list(self.pool), []

        clf_order = [clf for clf in self.pool if clf.id in error_vectors]
        error_matrix = np.array([error_vectors[clf.id] for clf in clf_order])

        kmeans = KMeans(n_clusters=2, n_init=3, max_iter=50, random_state=0)
        labels = kmeans.fit_predict(error_matrix)

        relevances = {clf.id: self._relevance(clf) for clf in clf_order}

        candidates = []
        rest = []
        for cluster_id in range(2):
            cluster_clfs = [clf for clf, lab in zip(clf_order, labels) if lab == cluster_id]
            cluster_clfs.sort(key=lambda c: relevances[c.id], reverse=True)
            candidates.extend(cluster_clfs[:cls_s])
            rest.extend(cluster_clfs[cls_s:])

        return candidates, rest

    def _ml_mmr_selection(self):
        candidates, rest = self._cluster_and_select_candidates()

        relevances = {clf.id: self._relevance(clf) for clf in candidates}

        self._cache_valid = False
        self._similarity_cache.clear()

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


        if self.use_label_coverage_constraint:
            selected = self._ensure_active_label_coverage(selected)
        if self.ensure_precision_family_coverage:
            selected = self._ensure_precision_family_coverage(selected)
        self._cache_valid = True
        return selected

    def _active_label_coverage_counts(self, classifiers):
        counts = np.zeros(self.n_labels, dtype=np.int32)
        for clf in classifiers:
            counts += self._component_label_mask(clf).astype(np.int32)
        return counts

    def _active_label_coverage_targets(self):
        pool_counts = self._active_label_coverage_counts(self.pool)
        possible = min(self.min_label_coverage, self.active_size, len(self.pool))
        return np.minimum(pool_counts, possible).astype(np.int32)

    def _label_coverage_deficit(self, counts, targets):
        return np.maximum(targets - counts, 0)

    def _candidate_label_coverage_gain(self, classifier, deficit):
        mask = self._component_label_mask(classifier).astype(np.int32)
        return int(np.sum(np.minimum(mask, deficit)))

    def _coverage_repair_candidates(self, selected):
        return [clf for clf in self.pool if clf not in selected]

    def _ensure_active_label_coverage(self, selected):
        if self.n_labels == 0 or len(self.pool) == 0:
            return selected

        selected = list(selected)
        targets = self._active_label_coverage_targets()
        if not np.any(targets):
            return selected

        while len(selected) < min(self.active_size, len(self.pool)):
            counts = self._active_label_coverage_counts(selected)
            deficit = self._label_coverage_deficit(counts, targets)
            if not np.any(deficit):
                break

            candidates = self._coverage_repair_candidates(selected)
            if not candidates:
                break

            best = max(
                candidates,
                key=lambda clf: (
                    self._candidate_label_coverage_gain(clf, deficit),
                    self._relevance(clf)
                )
            )
            if self._candidate_label_coverage_gain(best, deficit) <= 0:
                break
            selected.append(best)

        while len(selected) > 0:
            counts = self._active_label_coverage_counts(selected)
            deficit = self._label_coverage_deficit(counts, targets)
            current_deficit = int(np.sum(deficit))
            if current_deficit == 0:
                break

            candidates = self._coverage_repair_candidates(selected)
            if not candidates:
                break

            best_swap = None
            best_score = None
            for incoming in candidates:
                incoming_mask = self._component_label_mask(incoming).astype(np.int32)
                for replace_idx, outgoing in enumerate(selected):
                    outgoing_mask = self._component_label_mask(outgoing).astype(np.int32)
                    new_counts = counts + incoming_mask - outgoing_mask
                    new_deficit_vector = self._label_coverage_deficit(new_counts, targets)
                    if np.any(new_deficit_vector > deficit):
                        continue

                    new_deficit = int(np.sum(new_deficit_vector))
                    improvement = current_deficit - new_deficit
                    if improvement <= 0:
                        continue

                    score = (
                        improvement,
                        self._candidate_label_coverage_gain(incoming, deficit),
                        self._relevance(incoming),
                        -self._relevance(outgoing)
                    )
                    if best_score is None or score > best_score:
                        best_score = score
                        best_swap = (replace_idx, incoming)

            if best_swap is None:
                break

            replace_idx, incoming = best_swap
            selected[replace_idx] = incoming

        return selected

    def _coverage_deficit_total(self, selected, targets=None):
        if targets is None:
            targets = self._active_label_coverage_targets()
        counts = self._active_label_coverage_counts(selected)
        return int(np.sum(self._label_coverage_deficit(counts, targets)))

    def _ensure_precision_family_coverage(self, selected):
        if len(selected) == 0:
            return selected

        if any(clf.classifier_type == 'MLSAkNN' for clf in selected):
            return selected

        knn_candidates = [clf for clf in self.pool if clf.classifier_type == 'MLSAkNN']
        if not knn_candidates:
            return selected

        best_knn = max(knn_candidates, key=self._relevance)
        if best_knn in selected:
            return selected

        if len(selected) < self.active_size:
            selected.append(best_knn)
            return selected

        targets = self._active_label_coverage_targets()
        current_counts = self._active_label_coverage_counts(selected)
        current_deficit = self._label_coverage_deficit(current_counts, targets)
        best_replace = None
        best_score = None
        for idx, outgoing in enumerate(selected):
            candidate_selection = list(selected)
            candidate_selection[idx] = best_knn
            new_counts = self._active_label_coverage_counts(candidate_selection)
            new_deficit = self._label_coverage_deficit(new_counts, targets)
            if np.any(new_deficit > current_deficit):
                continue

            score = (
                -int(np.sum(new_deficit)),
                self._relevance(best_knn) - self._relevance(outgoing),
                -self._relevance(outgoing)
            )
            if best_score is None or score > best_score:
                best_score = score
                best_replace = idx

        if best_replace is not None:
            selected[best_replace] = best_knn
        return selected
    
    def _train_new_classifier(self, X, Y):
        self._update_n_features(X)
        feature_indices = self._choose_feature_indices()
        label_indices = self._choose_label_indices_for_new_component()
        clf = self._make_knn_classifier(
            len(self.pool),
            feature_indices=feature_indices,
            label_indices=label_indices
        )

        clf.id = f"MLSAkNN_{len(self.pool)}"
        self._fit_component(clf, X, Y)
        
        return clf

    def _aggregate_proba_by_coverage(self, proba_arr, coverage_arr=None,
                                     fallback=None):
        proba_arr = np.asarray(proba_arr, dtype=np.float64)
        if coverage_arr is None:
            return np.mean(proba_arr, axis=0)

        coverage_arr = np.asarray(coverage_arr, dtype=bool)
        proba_sum = np.sum(np.where(coverage_arr, proba_arr, 0.0), axis=0)
        vote_count = np.sum(coverage_arr, axis=0)
        out = (
            np.asarray(fallback, dtype=np.float64).copy()
            if fallback is not None else np.zeros(self.n_labels, dtype=np.float64)
        )
        covered = vote_count > 0
        out[covered] = proba_sum[covered] / vote_count[covered]
        return out

    def _aggregate_batch_proba_by_coverage(self, proba_stack, coverage_stack):
        proba_stack = np.asarray(proba_stack, dtype=np.float64)
        coverage_stack = np.asarray(coverage_stack, dtype=bool)
        proba_sum = np.sum(np.where(coverage_stack, proba_stack, 0.0), axis=0)
        vote_count = np.sum(coverage_stack, axis=0)
        out = np.zeros((proba_stack.shape[1], self.n_labels), dtype=np.float64)
        covered = vote_count > 0
        out[covered] = proba_sum[covered] / vote_count[covered]
        return out

    def _build_proba_sources(self, successful, proba_arr, coverage_arr=None):
        ensemble_source = self._aggregate_proba_by_coverage(proba_arr, coverage_arr)
        sources = {'ensemble': ensemble_source}

        if len(successful) > 1:
            precision_order = sorted(
                range(len(successful)),
                key=lambda i: self._precision_relevance(successful[i]),
                reverse=True
            )
            top_n = min(3, len(precision_order))
            top_idx = precision_order[:top_n]
            top_coverage = coverage_arr[top_idx] if coverage_arr is not None else None
            sources['precision'] = self._aggregate_proba_by_coverage(
                proba_arr[top_idx], top_coverage, fallback=ensemble_source
            )

        knn_idx = [i for i, clf in enumerate(successful) if clf.classifier_type == 'MLSAkNN']
        if knn_idx:
            knn_coverage = coverage_arr[knn_idx] if coverage_arr is not None else None
            sources['knn'] = self._aggregate_proba_by_coverage(
                proba_arr[knn_idx], knn_coverage, fallback=ensemble_source
            )

        return sources

    def _add_precision_knn_source(self, sources, successful, proba_arr,
                                  coverage_arr=None, x_arr=None):
        precision_knn = self._get_precision_knn()
        self.precision_knn = precision_knn
        if precision_knn is None:
            return sources

        for idx, clf in enumerate(successful):
            if clf is precision_knn:
                if coverage_arr is None:
                    sources['precision_knn'] = proba_arr[idx]
                else:
                    sources['precision_knn'] = self._aggregate_proba_by_coverage(
                        proba_arr[[idx]], coverage_arr[[idx]],
                        fallback=sources.get('ensemble')
                    )
                return sources

        if x_arr is None:
            return sources

        try:
            proba, coverage = self._component_predict_proba_global(precision_knn, x_arr)
            sources['precision_knn'] = self._aggregate_proba_by_coverage(
                proba[None, :], coverage[None, :],
                fallback=sources.get('ensemble')
            )
        except Exception as exc:
            self._warn_component_failure("Precision KNN probability prediction", precision_knn, exc)
        return sources

    def _top_k_prediction(self, scores, k):
        scores = np.asarray(scores, dtype=np.float64)
        out = np.zeros(self.n_labels, dtype=np.int32)
        if self.n_labels == 0:
            return out
        k = int(np.clip(k, 1, self.n_labels))
        top_idx = np.argsort(-scores)[:k]
        out[top_idx] = 1
        return out

    def _capped_threshold_prediction(self, proba, cap, threshold_floor=0.5):
        proba = np.asarray(proba, dtype=np.float64)
        thresholds = np.maximum(np.asarray(self.label_thresholds), threshold_floor)
        positive_idx = np.flatnonzero(proba >= thresholds)
        if len(positive_idx) == 0:
            return self._top_k_prediction(proba, 1)

        cap = int(np.clip(cap, 1, self.n_labels))
        keep = positive_idx[np.argsort(-proba[positive_idx])[:cap]]
        out = np.zeros(self.n_labels, dtype=np.int32)
        out[keep] = 1
        return out

    def _precision_mode_candidates(self, sources):
        candidates = {}
        priors = self._label_priors()
        thresholds = np.asarray(self.label_thresholds)

        for source_name, proba in sources.items():
            proba = np.asarray(proba, dtype=np.float64)
            variants = {
                'threshold': (proba >= thresholds).astype(np.int32),
                'cap1': self._capped_threshold_prediction(proba, 1),
                'cap2': self._capped_threshold_prediction(proba, 2),
                'top1': self._top_k_prediction(proba, 1),
                'top2': self._top_k_prediction(proba, 2),
            }
            candidates.update({f'{source_name}:{name}': pred for name, pred in variants.items()})

        ensemble_proba = np.asarray(sources['ensemble'], dtype=np.float64)
        candidates['prior:top1'] = self._top_k_prediction(priors, 1)

        for suffix, alpha in ((25, 0.25), (50, 0.50), (75, 0.75)):
            blended = (1.0 - alpha) * ensemble_proba + alpha * priors
            candidates[f'blend{suffix}:top1'] = self._top_k_prediction(blended, 1)
            candidates[f'blend{suffix}:cap2'] = self._capped_threshold_prediction(blended, 2)

        return candidates

    def _selected_precision_mode(self):
        if not self.precision_mode_history:
            return 'ensemble:threshold'

        eligible = {
            mode: hist for mode, hist in self.precision_mode_history.items()
            if (
                len(hist) >= self.precision_mode_min_samples
                and mode in self.precision_mode_recall_history
                and len(self.precision_mode_recall_history[mode]) >= self.precision_mode_min_samples
            )
        }
        if not eligible:
            return 'ensemble:threshold'

        baseline_mode = 'ensemble:threshold'
        baseline_recall = (
            float(np.mean(self.precision_mode_recall_history[baseline_mode]))
            if baseline_mode in self.precision_mode_recall_history else 0.0
        )
        recall_floor = max(0.0, 0.5 * baseline_recall)
        recall_safe = {
            mode: hist for mode, hist in eligible.items()
            if float(np.mean(self.precision_mode_recall_history[mode])) + 1e-12 >= recall_floor
        }
        if not recall_safe:
            return baseline_mode

        beta = max(float(self.fbeta), 1e-9)
        beta_sq = beta * beta

        def score(mode):
            precision = float(np.mean(self.precision_mode_history[mode]))
            recall = float(np.mean(self.precision_mode_recall_history[mode]))
            denom = beta_sq * precision + recall
            fbeta_score = (
                0.0 if denom <= 0.0
                else (1.0 + beta_sq) * precision * recall / denom
            )
            return (
                fbeta_score,
                precision,
                recall,
                len(self.precision_mode_history[mode]),
                mode == baseline_mode
            )

        return max(
            recall_safe,
            key=score
        )

    def _precision_prediction_from_sources(self, sources):
        candidates = self._precision_mode_candidates(sources)
        mode = self._selected_precision_mode()
        if mode not in candidates:
            mode = 'ensemble:threshold'
        return candidates[mode]

    def _update_precision_modes(self, sources, y_true):
        for mode, pred in self._precision_mode_candidates(sources).items():
            self.precision_mode_history[mode].append(self._example_precision(y_true, pred))
            self.precision_mode_recall_history[mode].append(self._example_recall(y_true, pred))
    
    def predict(self, x):
        if len(self.active_ensemble) == 0:
            ensemble = self.pool[:self.active_size]
        else:
            ensemble = self.active_ensemble

        x_arr = np.asarray(x, dtype=np.float64)

        proba_dict = {}  # clf.id -> proba array
        proba_list = []
        coverage_list = []
        successful = []
        for clf in ensemble:
            try:
                proba, coverage = self._component_predict_proba_global(clf, x_arr)
                proba_list.append(proba)
                coverage_list.append(coverage)
                successful.append(clf)
                proba_dict[clf.id] = proba  # already numpy from predict_proba
            except Exception as exc:
                self._warn_component_failure("Probability prediction", clf, exc)
                continue

        self._cached_probas = proba_dict

        if len(proba_list) == 0:
            self._cached_precision_sources = None
            return [0] * self.n_labels

        proba_arr = np.stack(proba_list)
        coverage_arr = np.stack(coverage_list)
        sources = self._build_proba_sources(successful, proba_arr, coverage_arr)
        sources = self._add_precision_knn_source(
            sources, successful, proba_arr, coverage_arr, x_arr
        )
        self._cached_precision_sources = sources
        predictions = self._precision_prediction_from_sources(sources).tolist()
        
        return predictions
    
    def _optimize_thresholds(self):
        if len(self.label_history) < 100:
            return

        recent_samples = list(self.data_window)[-200:]
        if len(recent_samples) < 50:
            return

        X_recent = np.asarray([s[0] for s in recent_samples], dtype=np.float64)
        Y_recent = np.array([s[1] for s in recent_samples])
        ensemble = self.active_ensemble[:3] if len(self.active_ensemble) >= 3 else self.active_ensemble
        if len(ensemble) == 0:
            ensemble = self.pool[:3]

        proba_list = []
        coverage_list = []
        for clf in ensemble:
            try:
                proba, coverage = self._component_predict_proba_batch_global(clf, X_recent)
                proba_list.append(proba)
                coverage_list.append(
                    np.broadcast_to(coverage, (len(X_recent), self.n_labels))
                )
            except Exception as exc:
                warnings.warn(
                    f"Skipping {getattr(clf, 'id', '<unknown>')} during threshold "
                    f"optimization: {exc}",
                    RuntimeWarning
                )
                continue

        if not proba_list:
            return
        proba_arr = self._aggregate_batch_proba_by_coverage(
            np.stack(proba_list),
            np.stack(coverage_list)
        )

        def sums(preds):
            tp_s = np.sum((preds == 1) & (Y_recent == 1), axis=1)
            fp_s = np.sum((preds == 1) & (Y_recent == 0), axis=1)
            fn_s = np.sum((preds == 0) & (Y_recent == 1), axis=1)
            return tp_s.astype(np.int32), fp_s.astype(np.int32), fn_s.astype(np.int32)

        def metrics(parts):
            tp_s, fp_s, fn_s = parts
            precision_s = _safe_divide(tp_s, tp_s + fp_s)
            recall_s = _safe_divide(tp_s, tp_s + fn_s)
            beta = max(float(self.fbeta), 1e-9)
            beta_sq = beta * beta
            fbeta_s = _safe_divide(
                (1.0 + beta_sq) * precision_s * recall_s,
                beta_sq * precision_s + recall_s
            )
            return tuple(float(np.mean(v)) for v in (precision_s, recall_s, fbeta_s))

        def score(metrics_):
            precision, recall, fbeta_score = metrics_
            return (fbeta_score, precision, recall)

        current_thresholds = np.asarray(self.label_thresholds, dtype=np.float64)
        current_preds = (proba_arr >= current_thresholds).astype(np.int32)
        current_parts = sums(current_preds)
        current_metrics = metrics(current_parts)
        recall_floor = max(0.0, 0.5 * current_metrics[1])
        best = {
            'thresholds': current_thresholds.copy(),
            'preds': current_preds.copy(),
            'parts': current_parts,
            'metrics': current_metrics,
        }

        def accept_full_candidate(test_thresholds):
            preds = (proba_arr >= test_thresholds).astype(np.int32)
            parts = sums(preds)
            candidate_metrics = metrics(parts)
            if (
                candidate_metrics[1] + 1e-12 >= recall_floor
                and score(candidate_metrics) > score(best['metrics'])
            ):
                best.update(thresholds=test_thresholds.copy(), preds=preds,
                            parts=parts, metrics=candidate_metrics)

        grid = np.arange(0.05, 0.96, 0.05)
        for thresh in grid:
            accept_full_candidate(np.full(self.n_labels, thresh, dtype=np.float64))

        for label_idx in range(self.n_labels):
            y_col = Y_recent[:, label_idx].astype(np.int32)
            old_col = best['preds'][:, label_idx].astype(np.int32)
            old_tp = ((y_col == 1) & (old_col == 1)).astype(np.int32)
            old_fp = ((y_col == 0) & (old_col == 1)).astype(np.int32)
            old_fn = ((y_col == 1) & (old_col == 0)).astype(np.int32)
            old_parts = (old_tp, old_fp, old_fn)
            label_best = None

            for thresh in np.unique(np.append(grid, best['thresholds'][label_idx])):
                new_col = (proba_arr[:, label_idx] >= thresh).astype(np.int32)
                if np.array_equal(new_col, old_col):
                    continue

                new_parts = (
                    ((y_col == 1) & (new_col == 1)).astype(np.int32),
                    ((y_col == 0) & (new_col == 1)).astype(np.int32),
                    ((y_col == 1) & (new_col == 0)).astype(np.int32),
                )
                parts = tuple(b - old + new for b, old, new in zip(best['parts'], old_parts, new_parts))
                candidate_metrics = metrics(parts)
                if candidate_metrics[1] + 1e-12 < recall_floor:
                    continue
                if label_best is None or score(candidate_metrics) > score(label_best['metrics']):
                    label_best = {
                        'threshold': float(thresh),
                        'col': new_col,
                        'parts': parts,
                        'metrics': candidate_metrics,
                    }

            if label_best and score(label_best['metrics']) > score(best['metrics']):
                best['thresholds'][label_idx] = label_best['threshold']
                best['preds'][:, label_idx] = label_best['col']
                best['parts'] = label_best['parts']
                best['metrics'] = label_best['metrics']

        if score(best['metrics']) > score(current_metrics):
            self.label_thresholds = best['thresholds'].tolist()
            self.precision_mode_history.clear()
            self.precision_mode_recall_history.clear()

    def learn_one(self, x, y, y_pred=None):
        used_internal_prediction = y_pred is None
        if y_pred is None:
            y_pred = self.predict(x)

        y_t = np.array(y)
        y_p = np.array(y_pred)
        tp, fp, fn = _example_counts(y_t, y_p)
        sample_f1 = 1.0 if tp + fp + fn == 0 else (2 * tp) / (2 * tp + fp + fn)

        cached_sources = (
            getattr(self, '_cached_precision_sources', None)
            if used_internal_prediction else None
        )
        if cached_sources is not None:
            self._update_precision_modes(cached_sources, y_t)

        self.label_history.append(y)
        self._update_label_stats(y)
        self._sample_counter += 1

        if self._sample_counter % self.threshold_update_freq == 0:
            self._optimize_thresholds()

        if self._sample_counter % 10 == 0:
            cached = getattr(self, '_cached_probas', {}) if used_internal_prediction else {}
            for clf in self.active_ensemble:
                try:
                    if clf.id in cached:
                        proba = cached[clf.id]
                        clf_pred = (proba >= 0.5).astype(int)
                    else:
                        clf_pred, _ = self._component_predict_global(clf, x)

                    clf_sa = self._component_example_f1(clf, y_t, clf_pred)
                    clf_precision = self._component_example_precision(clf, y_t, clf_pred)

                    if clf.id not in self.classifier_performance:
                        self.classifier_performance[clf.id] = deque(maxlen=100)
                    self.classifier_performance[clf.id].append(clf_sa)

                    if clf.id not in self.classifier_precision_performance:
                        self.classifier_precision_performance[clf.id] = deque(maxlen=100)
                    self.classifier_precision_performance[clf.id].append(clf_precision)

                    if clf.id not in self.error_history:
                        self.error_history[clf.id] = deque(maxlen=self.history_size)
                    self.error_history[clf.id].append(
                        self._component_error_vector(clf, y_t, clf_pred).tolist()
                    )
                except Exception as exc:
                    self._warn_component_failure("Performance tracking", clf, exc)
                    continue

        self._cached_probas = {}
        self._cached_precision_sources = None

        self.adwin.update(1.0 - sample_f1)  # type: ignore[arg-type]
        self.data_window.append((x, y))

        self._acc_running_sum += sample_f1
        self._acc_running_count += 1

        drift_detected = self.adwin.drift_detected
        if drift_detected:
            if len(self.data_window) >= 50:
                X_window = [item[0] for item in self.data_window]
                Y_window = [item[1] for item in self.data_window]
                new_clf = self._train_new_classifier(X_window, Y_window)

                if len(self.pool) >= self.pool_size:
                    self.pool.sort(key=lambda c: self._relevance(c))
                    self.pool.pop(0)
                self.pool.append(new_clf)
                self._new_component_added = True

        if self._acc_running_count >= self.theta or self._new_component_added:
            current_acc = self._acc_running_sum / self._acc_running_count

            if self._acc_at_last_theta is not None:
                intensity = current_acc - self._acc_at_last_theta
                if intensity >= 0:
                    self.lambda_param = min(1.0, self.lambda_param + self.lambda_delta)
                else:
                    self.lambda_param = max(0.0, self.lambda_param - self.lambda_delta)

            self._acc_at_last_theta = current_acc
            self._acc_running_sum = 0.0
            self._acc_running_count = 0
            self._new_component_added = False

            self.active_ensemble = self._ml_mmr_selection()

        for clf in self.active_ensemble:
            try:
                self._partial_fit_component(clf, x, y)
            except Exception as exc:
                self._warn_component_failure("Online partial_fit", clf, exc)
                continue

        precision_knn = self._get_precision_knn()
        self.precision_knn = precision_knn
        if precision_knn is not None and all(clf is not precision_knn for clf in self.active_ensemble):
            try:
                self._partial_fit_component(precision_knn, x, y)
            except Exception as exc:
                self._warn_component_failure("Precision KNN partial_fit", precision_knn, exc)

    def _calibrate_initial_precision_modes(self, X, Y):
        if len(X) == 0 or len(self.active_ensemble) == 0:
            return

        sample_count = min(100, len(X))
        start = len(X) - sample_count
        ensemble = self.active_ensemble

        for x, y in zip(X[start:], Y[start:]):
            proba_list = []
            coverage_list = []
            successful = []
            x_arr = np.asarray(x, dtype=np.float64)
            for clf in ensemble:
                try:
                    proba, coverage = self._component_predict_proba_global(clf, x_arr)
                    proba_list.append(proba)
                    coverage_list.append(coverage)
                    successful.append(clf)
                except Exception as exc:
                    self._warn_component_failure("Initial precision calibration", clf, exc)
                    continue
            if not proba_list:
                continue
            proba_arr = np.stack(proba_list)
            coverage_arr = np.stack(coverage_list)
            sources = self._build_proba_sources(successful, proba_arr, coverage_arr)
            sources = self._add_precision_knn_source(
                sources, successful, proba_arr, coverage_arr, x_arr
            )
            self._update_precision_modes(sources, y)
    
    def fit(self, X, Y, show_progress=True):
        self._update_n_features(X)
        self._assign_missing_feature_subspaces()

        for clf in tqdm(self.pool, desc="   Training pool", disable=not show_progress):
            self._fit_component(clf, X, Y)
            
        perf_samples = list(zip(X[-10:], Y[-10:]))
        for clf in self.pool:
            self.classifier_performance[clf.id] = deque(maxlen=100)
            self.classifier_precision_performance[clf.id] = deque(maxlen=100)
            for x, y in perf_samples:
                proba, _ = self._component_predict_proba_global(clf, x)
                pred = (np.asarray(proba) >= 0.5).astype(int)
                sa = self._component_example_f1(clf, y, pred)
                precision = self._component_example_precision(clf, y, pred)
                self.classifier_performance[clf.id].append(sa)
                self.classifier_precision_performance[clf.id].append(precision)
                
        self.active_ensemble = self._ml_mmr_selection()

        self._update_label_stats(np.asarray(Y))
        
        step = max(1, len(X) // self.window_size)
        for i in range(0, len(X), step):
            if len(self.data_window) >= self.window_size:
                break
            self.data_window.append((X[i], Y[i]))
            self.label_history.append(Y[i])
        
        self._optimize_thresholds()

        self._calibrate_initial_precision_modes(X, Y)
