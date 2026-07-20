"""ML-DynED: multi-label dynamic ensemble for streaming data with concept
drift. Orchestrator: state lives in __init__ here; behavior is organized
into themed mixins (see dyned_*.py).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"  # Prevent KMeans memory leak on Windows/MKL

import numpy as np
from collections import deque, defaultdict
import warnings
from dyned_metrics import _example_counts
from river import drift
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

from dyned_components import (  # noqa: F401  (re-exported for callers)
    BaseClassifier,
    MLSAkNNClassifier,
    ComponentAdapterMixin,
)
from dyned_metrics import MetricsMixin
from dyned_pool import PoolMixin
from dyned_similarity import SimilarityMixin
from dyned_selection import SelectionMixin
from dyned_prediction import PredictionMixin
from dyned_thresholds import ThresholdMixin
from dyned_decision import AdaptiveTopH
from dyned_hierarchy import PredictionTrace, TwoStageConfig, TwoStageMLDynED

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


class MLDynED(ComponentAdapterMixin, MetricsMixin, PoolMixin, SimilarityMixin,
              SelectionMixin, PredictionMixin, ThresholdMixin):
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
                 use_label_coverage_constraint=True):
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
        self.n_features = None
        self.data_window = deque(maxlen=window_size)
        self.label_history = deque(maxlen=window_size)  # Recent true labels for threshold adaptation

        self._next_knn_id = 0
        self.active_cluster_ensemble = []
        self.label_knn_pool = self._initialize_label_knn_pool()
        self.pool = self._initialize_heterogeneous_pool()
        self.active_ensemble = []
        self.precision_knn = None

        self.adwin = drift.ADWIN()

        self._acc_at_last_theta = None  # Subset accuracy at last checkpoint
        self._acc_running_sum = 0.0     # Running sum of subset accuracy since last checkpoint
        self._acc_running_count = 0     # Count since last checkpoint
        self._new_component_added = False  # Flag for triggering re-selection

        self.classifier_performance = {}  # Maps classifier id to recent example F1
        self.classifier_precision_performance = {}
        self.precision_knn = self._get_precision_knn()
        
        self.error_history = {}  # Maps classifier id to deque of recent error vectors
        self.history_size = 25  # Reduced for faster similarity computation
        
        self._similarity_cache = {}  # (id1, id2) -> similarity; cleared at each re-selection
        
        self.label_thresholds = [0.5] * n_labels
        self.threshold_update_freq = max(500, window_size * 2)  # Update thresholds less frequently
        self._sample_counter = 0
        self.last_prediction_scores = np.zeros(n_labels, dtype=np.float64)
        self.drift_count = 0

        self.label_positive_counts = np.zeros(n_labels, dtype=np.float64)
        self.label_observation_count = 0
        self.precision_mode_min_samples = 30
        self.precision_mode_history_size = 200
        self.precision_mode_history = defaultdict(
            lambda: deque(maxlen=self.precision_mode_history_size))
        self.precision_mode_recall_history = defaultdict(
            lambda: deque(maxlen=self.precision_mode_history_size))

    def _warn_component_failure(self, action, classifier, exc):
        warnings.warn(
            f"{action} failed for {getattr(classifier, 'id', '<unknown>')}: {exc}",
            RuntimeWarning
        )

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
                    # One decision rule regardless of cache state: threshold the
                    # component's probabilities at 0.5. This matches the seeding
                    # in fit() and scores the proba signal the ensemble actually
                    # aggregates. (Previously a cache miss fell back to the
                    # component's own predict(), mixing two different rules into
                    # the same relevance history depending on cache hits.)
                    if clf.id in cached:
                        proba = cached[clf.id]
                    else:
                        proba, _ = self._component_predict_proba_global(clf, x)
                    clf_pred = (np.asarray(proba) >= 0.5).astype(int)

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
                    self.error_history[clf.id].append((
                        self._sample_counter,
                        self._component_error_vector(clf, y_t, clf_pred).tolist(),
                    ))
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
            self.drift_count += 1
            if len(self.data_window) >= 50:
                X_window = [item[0] for item in self.data_window]
                Y_window = [item[1] for item in self.data_window]
                new_clf = self._train_new_classifier(X_window, Y_window)

                if len(self.pool) >= self.pool_size:
                    self.pool.sort(key=lambda c: self._relevance(c))
                    evicted = self.pool.pop(0)
                    self._discard_component_state(evicted)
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

    def fit(self, X, Y, show_progress=True):
        self._update_n_features(X)
        self._assign_missing_feature_subspaces()
        pool_components = self._all_pool_components()

        for clf in tqdm(pool_components, desc="   Training pool", disable=not show_progress):
            self._fit_component(clf, X, Y)
            
        perf_samples = list(zip(X[-10:], Y[-10:]))
        for clf in pool_components:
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
