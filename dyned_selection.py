"""Active-ensemble selection: clustering, ML-MMR, and coverage repair."""
import numpy as np
from sklearn.cluster import KMeans


class SelectionMixin:
    """Candidate clustering, MMR selection, label/family coverage repair."""

    def _cluster_label_knns(self, classifier):
        return list(getattr(classifier, 'label_knns', []))

    def _expanded_active_components(self, cluster_classifiers):
        active = []
        seen = set()
        for classifier in cluster_classifiers:
            for component in [classifier] + self._cluster_label_knns(classifier):
                component_key = id(component)
                if component_key in seen:
                    continue
                seen.add(component_key)
                active.append(component)
        return active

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

        # Error histories may have changed since the last selection, so start
        # fresh. Entries written during this selection are reused across MMR
        # iterations (the same pair is otherwise recomputed once per iteration).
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
        self.active_cluster_ensemble = list(selected)
        return self._expanded_active_components(selected)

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
