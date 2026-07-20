"""Bounded-memory prequential metrics for multilabel streams."""

from __future__ import division

import warnings

import numpy as np
from sklearn.metrics import average_precision_score, label_ranking_loss


def _divide(numerator, denominator):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


class PrequentialMultilabelMetrics:
    """Accumulate the design's six metric families in bounded chunks."""

    def __init__(self, n_labels, max_buffer_cells=250000, max_buffer_rows=2048):
        if int(n_labels) != n_labels or int(n_labels) < 1:
            raise ValueError("n_labels must be a positive integer")
        if int(max_buffer_cells) < 1 or int(max_buffer_rows) < 1:
            raise ValueError("buffer limits must be positive")
        self.n_labels = int(n_labels)
        self.chunk_rows = max(
            1,
            min(
                int(max_buffer_rows),
                int(max_buffer_cells) // self.n_labels,
            ),
        )
        self.label_tp = np.zeros(self.n_labels, dtype=np.int64)
        self.label_fp = np.zeros(self.n_labels, dtype=np.int64)
        self.label_fn = np.zeros(self.n_labels, dtype=np.int64)
        self.n_samples = 0
        self.mismatch_count = 0
        self.exact_count = 0
        self.example_accuracy_sum = 0.0
        self.example_precision_sum = 0.0
        self.example_recall_sum = 0.0
        self.example_f1_sum = 0.0
        self.ranking_loss_sum = 0.0
        self.average_precision_sum = 0.0
        self._targets = []
        self._predictions = []
        self._scores = []

    @staticmethod
    def _binary_row(values, n_labels, name):
        row = np.asarray(values).reshape(-1)
        if row.shape != (n_labels,):
            raise ValueError("%s must have length n_labels" % name)
        try:
            numeric = row.astype(np.float64)
        except (TypeError, ValueError):
            raise ValueError("%s must be binary" % name)
        if (not np.all(np.isfinite(numeric)) or
                not np.all((numeric == 0.0) | (numeric == 1.0))):
            raise ValueError("%s must be binary" % name)
        return numeric.astype(np.int8)

    def update(self, y_true, y_pred, scores):
        target = self._binary_row(y_true, self.n_labels, "y_true")
        prediction = self._binary_row(y_pred, self.n_labels, "y_pred")
        score = np.asarray(scores, dtype=np.float64).reshape(-1)
        if score.shape != (self.n_labels,):
            raise ValueError("scores must have length n_labels")
        if not np.all(np.isfinite(score)):
            raise ValueError("scores must be finite")
        self._targets.append(target)
        self._predictions.append(prediction)
        self._scores.append(score.copy())
        if len(self._targets) >= self.chunk_rows:
            self._flush()
        return self

    @property
    def buffered_rows(self):
        return len(self._targets)

    def _flush(self):
        if not self._targets:
            return
        targets = np.vstack(self._targets)
        predictions = np.vstack(self._predictions)
        scores = np.vstack(self._scores)
        rows = len(targets)

        true_positive = (targets == 1) & (predictions == 1)
        false_positive = (targets == 0) & (predictions == 1)
        false_negative = (targets == 1) & (predictions == 0)
        self.label_tp += true_positive.sum(axis=0, dtype=np.int64)
        self.label_fp += false_positive.sum(axis=0, dtype=np.int64)
        self.label_fn += false_negative.sum(axis=0, dtype=np.int64)
        self.mismatch_count += int(np.sum(targets != predictions))
        self.exact_count += int(np.sum(np.all(targets == predictions, axis=1)))

        tp = true_positive.sum(axis=1)
        fp = false_positive.sum(axis=1)
        fn = false_negative.sum(axis=1)
        precision = _divide(tp, tp + fp)
        recall = _divide(tp, tp + fn)
        f1 = _divide(2.0 * precision * recall, precision + recall)
        accuracy = _divide(tp, tp + fp + fn)
        self.example_accuracy_sum += float(np.sum(accuracy))
        self.example_precision_sum += float(np.sum(precision))
        self.example_recall_sum += float(np.sum(recall))
        self.example_f1_sum += float(np.sum(f1))

        if self.n_labels > 1:
            self.ranking_loss_sum += float(
                label_ranking_loss(targets, scores) * rows
            )
        positive_rows = np.sum(targets, axis=1) > 0
        positive_count = int(np.sum(positive_rows))
        if self.n_labels == 1:
            self.average_precision_sum += float(positive_count)
        elif positive_count:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.average_precision_sum += float(
                    average_precision_score(
                        targets[positive_rows],
                        scores[positive_rows],
                        average="samples",
                    )
                    * positive_count
                )

        self.n_samples += rows
        self._targets.clear()
        self._predictions.clear()
        self._scores.clear()

    def compute(self):
        self._flush()
        if self.n_samples == 0:
            raise ValueError("at least one observation is required")

        label_precision = _divide(self.label_tp, self.label_tp + self.label_fp)
        label_recall = _divide(self.label_tp, self.label_tp + self.label_fn)
        label_f1 = _divide(
            2.0 * label_precision * label_recall,
            label_precision + label_recall,
        )
        total_tp = int(np.sum(self.label_tp))
        total_fp = int(np.sum(self.label_fp))
        total_fn = int(np.sum(self.label_fn))
        micro_precision = float(_divide(total_tp, total_tp + total_fp))
        micro_recall = float(_divide(total_tp, total_tp + total_fn))
        micro_f1 = float(_divide(
            2.0 * micro_precision * micro_recall,
            micro_precision + micro_recall,
        ))
        denominator = float(self.n_samples)
        hamming_loss = self.mismatch_count / (
            denominator * self.n_labels
        )
        subset_accuracy = self.exact_count / denominator
        return {
            "n_samples": int(self.n_samples),
            "subset_accuracy": float(subset_accuracy),
            "exact_match_accuracy": float(subset_accuracy),
            "hamming_loss": float(hamming_loss),
            "hamming_score": float(1.0 - hamming_loss),
            "example_accuracy": self.example_accuracy_sum / denominator,
            "example_precision": self.example_precision_sum / denominator,
            "example_recall": self.example_recall_sum / denominator,
            "example_f1": self.example_f1_sum / denominator,
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": micro_f1,
            "macro_precision": float(np.mean(label_precision)),
            "macro_recall": float(np.mean(label_recall)),
            "macro_f1": float(np.mean(label_f1)),
            "ranking_loss": self.ranking_loss_sum / denominator,
            "average_precision": self.average_precision_sum / denominator,
        }


__all__ = ["PrequentialMultilabelMetrics"]
