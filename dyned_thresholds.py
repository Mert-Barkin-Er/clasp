"""Adaptive per-label decision threshold optimization."""
import numpy as np
import warnings
from dyned_metrics import _safe_divide


class ThresholdMixin:
    """Windowed grid + per-label coordinate search over label thresholds."""

    def _optimize_thresholds(self):
        if len(self.label_history) < 100:
            return

        recent_samples = list(self.data_window)[-200:]
        if len(recent_samples) < 50:
            return

        X_recent = np.asarray([s[0] for s in recent_samples], dtype=np.float64)
        Y_recent = np.array([s[1] for s in recent_samples])
        cluster_ensemble = getattr(self, 'active_cluster_ensemble', [])[:3]
        ensemble = self._expanded_active_components(cluster_ensemble)
        if len(ensemble) == 0:
            ensemble = self._expanded_active_components(self.pool[:3])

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

        def label_parts(y_col, pred_col):
            return (
                ((y_col == 1) & (pred_col == 1)).astype(np.int32),
                ((y_col == 0) & (pred_col == 1)).astype(np.int32),
                ((y_col == 1) & (pred_col == 0)).astype(np.int32),
            )

        for label_idx in range(self.n_labels):
            y_col = Y_recent[:, label_idx].astype(np.int32)
            old_col = best['preds'][:, label_idx].astype(np.int32)
            old_parts = label_parts(y_col, old_col)
            label_best = None

            for thresh in np.unique(np.append(grid, best['thresholds'][label_idx])):
                new_col = (proba_arr[:, label_idx] >= thresh).astype(np.int32)
                if np.array_equal(new_col, old_col):
                    continue

                new_parts = label_parts(y_col, new_col)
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
