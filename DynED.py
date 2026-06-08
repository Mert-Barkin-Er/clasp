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
    def __init__(self):
        self.classifier_type = "base"
        self.id: str = ""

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
    def __init__(self, n_labels):
        super().__init__()
        self.classifier_type = "MLHT"
        self.n_labels = n_labels
        self.classifiers = [_make_online_binary_clf(i) for i in range(n_labels)]
        self.fitted = np.zeros(n_labels, dtype=bool)
        self.active_labels = set()  # Labels seen with y=1 at least once
        self._x_buf = None  # Reusable buffer for input

    def fit(self, X, Y):
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.int32)
        label_sums = Y_arr.sum(axis=0)
        n_samples = Y_arr.shape[0]
        trainable = np.where((label_sums > 0) & (label_sums < n_samples))[0]
        self.active_labels = set(trainable.tolist())
        
        for k in trainable:
            yk = Y_arr[:, k]
            self.classifiers[k].fit(X_arr, yk)
            self.fitted[k] = True

    def partial_fit(self, x, y):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(y, dtype=np.int32)
        
        new_positives = np.where(y_arr == 1)[0]
        for k in new_positives:
            if k not in self.active_labels:
                self.active_labels.add(k)
        
        for k in self.active_labels:
            self.classifiers[k].partial_fit(x_arr, [int(y_arr[k])], classes=[0, 1])
            self.fitted[k] = True

    def predict(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        out = np.zeros(self.n_labels, dtype=np.int32)
        for k in self.active_labels:
            if self.fitted[k]:
                out[k] = int(self.classifiers[k].predict(x_arr)[0])
        return out.tolist()

    def predict_proba(self, x):
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        probs = np.zeros(self.n_labels, dtype=np.float64)  # Default 0.0 for inactive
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
        self.active_labels = set()

    def fit(self, X, Y):
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.int32)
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
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        y_arr = np.asarray(y, dtype=np.int32)
        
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
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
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
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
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
    pass
class MLSAkNNClassifier(BaseClassifier):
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
    
    def __init__(self, n_labels, pool_size=50, active_size=10,
                 lambda_init=.6, lambda_delta=0.1, window_size=500,
                 theta=500, fbeta=0.5):
        self.n_labels = n_labels
        self.pool_size = pool_size
        self.active_size = active_size
        self.lambda_param = lambda_init
        self.lambda_delta = lambda_delta
        self.window_size = window_size
        self.theta = theta
        self.fbeta = fbeta

        self.pool = self._initialize_heterogeneous_pool()
        self.active_ensemble = []
        self.precision_knn = None

        self.adwin = drift.ADWIN()

        self._acc_at_last_theta = None  # Subset accuracy at last checkpoint
        self._acc_running_sum = 0.0     # Running sum of subset accuracy since last checkpoint
        self._acc_running_count = 0     # Count since last checkpoint
        self._new_component_added = False  # Flag for triggering re-selection

        self.lsh_undersampler = LSHUndersampler()
        
        self.data_window = deque(maxlen=window_size)
        
        self.classifier_performance = {}  # Maps classifier id to recent subset accuracy
        self.classifier_precision_performance = {}
        self.precision_knn = self._get_precision_knn()
        
        self.pred_history = {}  # Maps classifier id to deque of recent predictions
        self.error_history = {}  # Maps classifier id to deque of recent error vectors
        self.history_size = 25  # Reduced for faster similarity computation
        
        self._similarity_cache = {}  # (id1, id2) -> similarity
        self._cache_valid = False
        
        self.label_thresholds = [0.5] * n_labels
        self.label_history = deque(maxlen=window_size)  # Recent true labels for threshold adaptation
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
        
    def _initialize_heterogeneous_pool(self):
        pool = []

        n_knn = max(1, int(round(self.pool_size * 0.25))) if self.pool_size > 1 else 0
        n_mlht = self.pool_size - n_knn
        for i in range(n_mlht):
            clf = MLHT(self.n_labels)
            clf.id = f"MLHT_{i}"
            pool.append(clf)

        for i in range(n_knn):
            clf = self._make_knn_classifier(i)
            clf.id = f"MLSAkNN_{i}"
            pool.append(clf)

        return pool

    def _make_knn_classifier(self, idx):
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
            self.n_labels,
            max_window_size=max_window_size,
            min_window_size=min_window_size,
            penalty=penalties[cfg_idx],
            reduction_ratio=reductions[cfg_idx],
            metric=metrics[cfg_idx],
            k_history_size=k_histories[cfg_idx]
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

    def _relevance(self, classifier):
        f1 = np.mean(self.classifier_performance.get(classifier.id, [0.5]))
        precision = np.mean(self.classifier_precision_performance.get(classifier.id, [0.5]))
        return 0.7 * precision + 0.3 * f1

    def _precision_relevance(self, classifier):
        clf_id = classifier.id
        if clf_id not in self.classifier_precision_performance:
            return self._relevance(classifier)

        perf = self.classifier_precision_performance[clf_id]
        if len(perf) == 0:
            return self._relevance(classifier)

        return np.mean(perf)
    
    def _similarity(self, clf1, clf2):
        id1, id2 = clf1.id, clf2.id
        
        cache_key = (min(id1, id2), max(id1, id2))  # Symmetric key
        if self._cache_valid and cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]
        
        hist1 = self.error_history.get(id1, [])
        hist2 = self.error_history.get(id2, [])
        
        if len(hist1) < 10 or len(hist2) < 10:
            sim = 0.3 if clf1.classifier_type == clf2.classifier_type else 0.1
            self._similarity_cache[cache_key] = sim
            return sim
        
        min_len = min(len(hist1), len(hist2))
        arr1 = np.array(list(hist1)[-min_len:])
        arr2 = np.array(list(hist2)[-min_len:])
        
        mean_hamming_dist = np.mean(arr1 != arr2)
        sim = 1.0 - mean_hamming_dist
        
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
                preds = clf.predict_batch(X_win)
                errors = np.mean(preds != Y_win, axis=1)
            except Exception:
                errors = np.ones(len(window))
            error_vectors[clf.id] = errors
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


        selected = self._ensure_precision_family_coverage(selected)
        self._cache_valid = True
        return selected

    def _ensure_precision_family_coverage(self, selected):
        if len(selected) == 0:
            return selected

        if any(clf.classifier_type == 'MLSAkNN' for clf in selected):
            return selected

        knn_candidates = [clf for clf in self.pool if clf.classifier_type == 'MLSAkNN']
        if not knn_candidates:
            return selected

        best_knn = max(knn_candidates, key=self._precision_relevance)
        if best_knn in selected:
            return selected

        if len(selected) < self.active_size:
            selected.append(best_knn)
            return selected

        replace_idx = min(
            range(len(selected)),
            key=lambda i: (self._precision_relevance(selected[i]), self._relevance(selected[i]))
        )
        selected[replace_idx] = best_knn
        return selected
    
    def _train_new_classifier(self, X, Y):
        clf_type = np.random.choice(['MLHT', 'MLSAkNN'], p=[0.75, 0.25])

        if clf_type == 'MLHT':
            clf = MLHT(self.n_labels)
        else:
            clf = self._make_knn_classifier(len(self.pool))

        clf.id = f"{clf_type}_{len(self.pool)}"
        clf.fit(X, Y)
        
        return clf

    def _build_proba_sources(self, successful, proba_arr):
        sources = {'ensemble': np.mean(proba_arr, axis=0)}

        if len(successful) > 1:
            precision_order = sorted(
                range(len(successful)),
                key=lambda i: self._precision_relevance(successful[i]),
                reverse=True
            )
            top_n = min(3, len(precision_order))
            sources['precision'] = np.mean(proba_arr[precision_order[:top_n]], axis=0)

        knn_idx = [i for i, clf in enumerate(successful) if clf.classifier_type == 'MLSAkNN']
        if knn_idx:
            sources['knn'] = np.mean(proba_arr[knn_idx], axis=0)

        return sources

    def _add_precision_knn_source(self, sources, successful, proba_arr, x_arr=None):
        precision_knn = self._get_precision_knn()
        self.precision_knn = precision_knn
        if precision_knn is None:
            return sources

        for idx, clf in enumerate(successful):
            if clf is precision_knn:
                sources['precision_knn'] = proba_arr[idx]
                return sources

        if x_arr is None:
            return sources

        try:
            sources['precision_knn'] = precision_knn.predict_proba(x_arr)
        except:
            pass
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

        recall_safe = {
            mode: hist for mode, hist in eligible.items()
            if float(np.mean(self.precision_mode_recall_history[mode])) + 1e-12 >= baseline_recall
        }
        if not recall_safe:
            return baseline_mode

        return max(
            recall_safe,
            key=lambda mode: (
                float(np.mean(self.precision_mode_history[mode])),
                float(np.mean(self.precision_mode_recall_history[mode])),
                len(self.precision_mode_history[mode]),
                mode == 'ensemble:threshold'
            )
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
        successful = []
        for clf in ensemble:
            try:
                proba = clf.predict_proba(x_arr)
                proba_list.append(proba)
                successful.append(clf)
                proba_dict[clf.id] = proba  # already numpy from predict_proba
            except:
                continue

        self._cached_probas = proba_dict

        if len(proba_list) == 0:
            self._cached_precision_sources = None
            return [0] * self.n_labels

        proba_arr = np.stack(proba_list)
        sources = self._build_proba_sources(successful, proba_arr)
        sources = self._add_precision_knn_source(sources, successful, proba_arr, x_arr)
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

        proba_sum = np.zeros((len(X_recent), self.n_labels), dtype=np.float64)
        n_successful = 0
        for clf in ensemble:
            try:
                proba_sum += clf.predict_proba_batch(X_recent)
                n_successful += 1
            except:
                continue

        if n_successful == 0:
            return
        proba_arr = proba_sum / n_successful

        def sums(preds):
            tp_s = np.sum((preds == 1) & (Y_recent == 1), axis=1)
            fp_s = np.sum((preds == 1) & (Y_recent == 0), axis=1)
            fn_s = np.sum((preds == 0) & (Y_recent == 1), axis=1)
            return tp_s.astype(np.int32), fp_s.astype(np.int32), fn_s.astype(np.int32)

        def metrics(parts):
            tp_s, fp_s, fn_s = parts
            precision_s = _safe_divide(tp_s, tp_s + fp_s)
            recall_s = _safe_divide(tp_s, tp_s + fn_s)
            f1_s = _safe_divide(2 * precision_s * recall_s, precision_s + recall_s)
            return tuple(float(np.mean(v)) for v in (precision_s, recall_s, f1_s))

        def score(metrics_):
            precision, recall, f1_score = metrics_
            return (precision, f1_score, recall)

        current_thresholds = np.asarray(self.label_thresholds, dtype=np.float64)
        current_preds = (proba_arr >= current_thresholds).astype(np.int32)
        current_parts = sums(current_preds)
        current_metrics = metrics(current_parts)
        recall_floor = current_metrics[1] - 1e-12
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
        if y_pred is None:
            y_pred = self.predict(x)

        y_t = np.array(y)
        y_p = np.array(y_pred)
        tp, fp, fn = _example_counts(y_t, y_p)
        sample_f1 = 1.0 if tp + fp + fn == 0 else (2 * tp) / (2 * tp + fp + fn)

        cached_sources = getattr(self, '_cached_precision_sources', None)
        if cached_sources is not None:
            self._update_precision_modes(cached_sources, y_t)

        self.label_history.append(y)
        self._update_label_stats(y)
        self._sample_counter += 1

        if self._sample_counter % self.threshold_update_freq == 0:
            self._optimize_thresholds()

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
                    clf_precision = self._example_precision(y_t, clf_pred)

                    if clf.id not in self.classifier_performance:
                        self.classifier_performance[clf.id] = deque(maxlen=100)
                    self.classifier_performance[clf.id].append(clf_sa)

                    if clf.id not in self.classifier_precision_performance:
                        self.classifier_precision_performance[clf.id] = deque(maxlen=100)
                    self.classifier_precision_performance[clf.id].append(clf_precision)

                    if clf.id not in self.error_history:
                        self.error_history[clf.id] = deque(maxlen=self.history_size)
                    self.error_history[clf.id].append((y_t != clf_pred).astype(int).tolist())
                except:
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
                clf.partial_fit(x, y)
            except:
                continue

        precision_knn = self._get_precision_knn()
        self.precision_knn = precision_knn
        if precision_knn is not None and all(clf is not precision_knn for clf in self.active_ensemble):
            try:
                precision_knn.partial_fit(x, y)
            except:
                pass

    def _calibrate_initial_precision_modes(self, X, Y):
        if len(X) == 0 or len(self.active_ensemble) == 0:
            return

        sample_count = min(100, len(X))
        start = len(X) - sample_count
        ensemble = self.active_ensemble

        for x, y in zip(X[start:], Y[start:]):
            proba_list = []
            successful = []
            x_arr = np.asarray(x, dtype=np.float64)
            for clf in ensemble:
                try:
                    proba_list.append(clf.predict_proba(x_arr))
                    successful.append(clf)
                except:
                    continue
            if not proba_list:
                continue
            proba_arr = np.stack(proba_list)
            sources = self._build_proba_sources(successful, proba_arr)
            sources = self._add_precision_knn_source(sources, successful, proba_arr, x_arr)
            self._update_precision_modes(sources, y)
    
    def fit(self, X, Y, show_progress=True):
        for clf in tqdm(self.pool, desc="   Training pool", disable=not show_progress):
            clf.fit(X, Y)
            
        perf_samples = list(zip(X[-10:], Y[-10:]))
        for clf in self.pool:
            self.classifier_performance[clf.id] = deque(maxlen=100)
            self.classifier_precision_performance[clf.id] = deque(maxlen=100)
            for x, y in perf_samples:
                proba = clf.predict_proba(x)
                pred = (np.asarray(proba) >= 0.5).astype(int)
                sa = self._example_f1(y, pred)
                precision = self._example_precision(y, pred)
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
