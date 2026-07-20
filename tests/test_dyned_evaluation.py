import unittest

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    label_ranking_loss,
    precision_score,
    recall_score,
)

from dyned_evaluation import PrequentialMultilabelMetrics


class PrequentialMetricsTests(unittest.TestCase):
    def test_matches_batch_metrics_with_ties_and_zero_rows(self):
        y_true = np.asarray([
            [1, 0, 1, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [0, 1, 0, 1],
        ])
        y_pred = np.asarray([
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 1],
            [0, 1, 1, 0],
        ])
        scores = np.asarray([
            [0.8, 0.8, 0.2, 0.1],
            [0.4, 0.3, 0.2, 0.1],
            [0.7, 0.6, 0.5, 0.4],
            [0.1, 0.9, 0.9, 0.2],
        ])
        tracker = PrequentialMultilabelMetrics(
            4, max_buffer_cells=8, max_buffer_rows=2
        )
        for target, prediction, score in zip(y_true, y_pred, scores):
            tracker.update(target, prediction, score)
            self.assertLessEqual(tracker.buffered_rows, 1)
        result = tracker.compute()

        self.assertAlmostEqual(
            result["hamming_loss"], np.mean(y_true != y_pred)
        )
        self.assertAlmostEqual(
            result["subset_accuracy"], np.mean(np.all(y_true == y_pred, axis=1))
        )
        self.assertAlmostEqual(
            result["micro_f1"],
            f1_score(y_true, y_pred, average="micro", zero_division=0),
        )
        self.assertAlmostEqual(
            result["macro_precision"],
            precision_score(y_true, y_pred, average="macro", zero_division=0),
        )
        self.assertAlmostEqual(
            result["macro_recall"],
            recall_score(y_true, y_pred, average="macro", zero_division=0),
        )
        self.assertAlmostEqual(
            result["ranking_loss"], label_ranking_loss(y_true, scores)
        )
        positive = np.sum(y_true, axis=1) > 0
        expected_ap = (
            average_precision_score(
                y_true[positive], scores[positive], average="samples"
            ) * np.sum(positive) / len(y_true)
        )
        self.assertAlmostEqual(result["average_precision"], expected_ap)

        tp = np.sum((y_true == 1) & (y_pred == 1), axis=1)
        fp = np.sum((y_true == 0) & (y_pred == 1), axis=1)
        fn = np.sum((y_true == 1) & (y_pred == 0), axis=1)
        expected_jaccard = np.divide(
            tp, tp + fp + fn,
            out=np.zeros_like(tp, dtype=float),
            where=(tp + fp + fn) != 0,
        ).mean()
        self.assertAlmostEqual(result["example_accuracy"], expected_jaccard)

    def test_single_label_ranking_and_ap(self):
        tracker = PrequentialMultilabelMetrics(1)
        tracker.update([0], [0], [0.9])
        tracker.update([1], [1], [0.1])
        result = tracker.compute()
        self.assertEqual(result["ranking_loss"], 0.0)
        self.assertEqual(result["average_precision"], 0.5)

    def test_rejects_invalid_rows(self):
        tracker = PrequentialMultilabelMetrics(2)
        with self.assertRaises(ValueError):
            tracker.update([0, 2], [0, 0], [0.1, 0.2])
        with self.assertRaises(ValueError):
            tracker.update([0, 1], [0, 1], [0.1, np.nan])


if __name__ == "__main__":
    unittest.main()
