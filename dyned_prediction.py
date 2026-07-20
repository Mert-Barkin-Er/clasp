"""Prediction pipeline: proba sources, aggregation, and precision modes."""
import numpy as np


class PredictionMixin:
    """Source construction, coverage-aware aggregation, mode selection, predict()."""

    def _get_precision_knn(self):
        knn_candidates = [clf for clf in self.pool if clf.classifier_type == 'MLSAkNN']
        if not knn_candidates:
            return None

        current = getattr(self, 'precision_knn', None)
        if current in knn_candidates:
            return current

        return max(knn_candidates, key=self._precision_relevance)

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

    def predict(self, x):
        if len(self.active_ensemble) == 0:
            ensemble = self._expanded_active_components(self.pool[:self.active_size])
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
            self.last_prediction_scores = np.zeros(
                self.n_labels, dtype=np.float64
            )
            return [0] * self.n_labels

        proba_arr = np.stack(proba_list)
        coverage_arr = np.stack(coverage_list)
        sources = self._build_proba_sources(successful, proba_arr, coverage_arr)
        sources = self._add_precision_knn_source(
            sources, successful, proba_arr, coverage_arr, x_arr
        )
        self._cached_precision_sources = sources
        # Publicly inspectable raw score vector for ranking metrics.  The
        # legacy decision policy may select a capped/top-k mode, while this
        # coverage-aware ensemble probability remains its continuous score.
        self.last_prediction_scores = np.asarray(
            sources['ensemble'], dtype=np.float64
        ).copy()
        predictions = self._precision_prediction_from_sources(sources).tolist()
        
        return predictions
