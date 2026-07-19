"""Example-based multi-label metrics and component relevance scores."""
import numpy as np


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


class MetricsMixin:
    """Per-sample F1/precision/recall, error vectors, relevance."""

    def _example_f1(self, y_true, y_pred):
        tp, fp, fn = _example_counts(y_true, y_pred)
        return 1.0 if tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))

    def _example_precision(self, y_true, y_pred):
        tp, fp, _ = _example_counts(y_true, y_pred)
        return 0.0 if tp + fp == 0 else float(tp / (tp + fp))

    def _example_recall(self, y_true, y_pred):
        tp, _, fn = _example_counts(y_true, y_pred)
        return 0.0 if tp + fn == 0 else float(tp / (tp + fn))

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

    def _relevance(self, classifier):
        return np.mean(self.classifier_performance.get(classifier.id, [0.5]))

    def _precision_relevance(self, classifier):
        perf = self.classifier_precision_performance.get(classifier.id)
        return np.mean(perf) if perf else self._relevance(classifier)
