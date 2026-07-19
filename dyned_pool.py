"""Pool construction, feature/label subspaces, and component lifecycle."""
import numpy as np
from sklearn.cluster import KMeans
import warnings
from dyned_components import MLSAkNNClassifier
from dyned_metrics import _safe_divide


class PoolMixin:
    """Creating, grouping, training, and evicting pool components."""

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

    def _next_knn_component_id(self, role):
        component_id = f"MLSAkNN_{role}_{self._next_knn_id}"
        self._next_knn_id += 1
        return component_id

    def _all_pool_components(self):
        components = []
        seen = set()
        for component in list(self.pool) + list(self.label_knn_pool):
            component_key = id(component)
            if component_key in seen:
                continue
            seen.add(component_key)
            components.append(component)
        return components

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
            classifiers = self._all_pool_components()

        for clf in classifiers:
            if clf.feature_indices is None:
                clf.feature_indices = self._choose_feature_indices()

    def _initialize_label_knn_pool(self):
        label_knns = []
        for label_idx in range(self.n_labels):
            label_clf = self._make_knn_classifier(
                self.pool_size + label_idx,
                feature_indices=self._choose_feature_indices(),
                label_indices=np.array([label_idx], dtype=np.int64)
            )
            label_clf.id = self._next_knn_component_id("label")
            label_knns.append(label_clf)
        return label_knns

    def _label_knns_for_indices(self, label_indices):
        if label_indices is None:
            label_indices = np.arange(self.n_labels, dtype=np.int64)
        label_knns = []
        for label_idx in np.asarray(label_indices, dtype=np.int64):
            label_idx = int(label_idx)
            if 0 <= label_idx < len(self.label_knn_pool):
                label_knns.append(self.label_knn_pool[label_idx])
        return label_knns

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
            clf.id = self._next_knn_component_id("cluster")
            clf.label_knns = self._label_knns_for_indices(label_indices)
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
            max_window_size=max_window_size,
            min_window_size=min_window_size,
            penalty=penalties[cfg_idx],
            reduction_ratio=reductions[cfg_idx],
            metric=metrics[cfg_idx],
            k_history_size=k_histories[cfg_idx],
            feature_indices=feature_indices,
            label_indices=label_indices
        )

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

        # Y_recent comes from _recent_label_matrix, which already guarantees a
        # 2D (n_samples, n_labels) binary matrix.
        Y = np.asarray(Y_recent, dtype=np.float64)
        if Y.size == 0:
            return np.eye(self.n_labels, dtype=np.float64)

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

    def _discard_component_state(self, classifier):
        """Drop per-component tracking state when a component leaves the pool.

        Without this, histories for evicted components accumulate forever on
        long streams with frequent drift. Safe to call at eviction time:
        eviction sets _new_component_added, so the active ensemble is rebuilt
        from the pool later in the same learn_one call and the evicted
        component receives no further tracking or updates. The component's
        label KNNs are shared via label_knn_pool and are not touched.
        """
        clf_id = classifier.id
        self.classifier_performance.pop(clf_id, None)
        self.classifier_precision_performance.pop(clf_id, None)
        self.error_history.pop(clf_id, None)

    def _train_new_classifier(self, X, Y):
        self._update_n_features(X)
        feature_indices = self._choose_feature_indices()
        label_indices = self._choose_label_indices_for_new_component()
        clf = self._make_knn_classifier(
            len(self.pool),
            feature_indices=feature_indices,
            label_indices=label_indices
        )

        clf.id = self._next_knn_component_id("cluster")
        clf.label_knns = self._label_knns_for_indices(label_indices)
        self._fit_component(clf, X, Y)
        
        return clf
