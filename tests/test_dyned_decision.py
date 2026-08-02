import unittest
from unittest.mock import patch

import numpy as np

from dyned_decision import AdaptiveTopH
from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_two_stage import (
    GateSelection,
    TwoStageLabelClusterModel,
    TwoStagePrediction,
)


def small_config(**overrides):
    values = dict(
        cooccurrence_decay=0.0,
        confidence=0.99,
        global_min_effective_samples=20.0,
        cohesion_min_effective_samples=10.0,
        cluster_method="greedy_modularity",
        threshold_min_samples=2,
        threshold_update_frequency=2,
        threshold_history_size=5,
        random_state=7,
    )
    values.update(overrides)
    return TwoStageConfig(**values)


class AdaptiveTopHTests(unittest.TestCase):
    def test_bounded_tracker_and_deterministic_ties(self):
        tracker = AdaptiveTopH(
            4, decay_rate=0.0, confidence=0.99,
            initial_cardinality=1,
        )
        np.testing.assert_array_equal(
            tracker.predict([0.5, 0.5, 0.5, 0.5]), [1, 0, 0, 0]
        )
        self.assertEqual(tracker.update(2, 1), 2)
        np.testing.assert_array_equal(
            tracker.predict(
                [0.5, 0.5, 0.5, 0.5], eligible_labels=(1, 2, 3)
            ),
            [0, 1, 1, 0],
        )
        diagnostic = tracker.diagnostics()
        self.assertEqual(diagnostic["n_updates"], 1)
        self.assertEqual(diagnostic["n_changes"], 1)
        self.assertEqual(diagnostic["mean_cardinality"], 2.0)

    def test_top_h_updates_only_after_emitted_prediction(self):
        model = TwoStageMLDynED(
            4, config=small_config(
                decision_mode="top_h",
                top_h_initial_cardinality=1,
            )
        )
        first = model.predict_detailed([0.0])
        self.assertEqual(first.decision_mode, "top_h")
        self.assertEqual(first.decision_h, 1)
        self.assertEqual(np.count_nonzero(first.prediction), 1)

        model.learn_one(
            [0.0], [0, 1, 1, 0], prediction_trace=first
        )
        second = model.predict_detailed([0.0])
        self.assertEqual(second.decision_h, 2)
        self.assertEqual(np.count_nonzero(second.prediction), 2)
        self.assertEqual(
            model.diagnostics()["decision"]["top_h"]["n_updates"], 1
        )

    def test_threshold_default_matches_explicit_mode(self):
        default = TwoStageMLDynED(3, config=small_config(confidence=0.05))
        explicit = TwoStageMLDynED(
            3, config=small_config(
                confidence=0.05, decision_mode="threshold"
            )
        )
        examples = [
            ([0.0], [1, 0, 0]),
            ([1.0], [0, 1, 1]),
            ([0.5], [1, 0, 1]),
        ]
        for x, y in examples:
            left = default.predict_detailed(x)
            right = explicit.predict_detailed(x)
            np.testing.assert_array_equal(left.prediction, right.prediction)
            np.testing.assert_array_equal(
                left.combined_scores, right.combined_scores
            )
            default.learn_one(x, y, prediction_trace=left)
            explicit.learn_one(x, y, prediction_trace=right)
        np.testing.assert_array_equal(
            default.threshold_optimizer.thresholds,
            explicit.threshold_optimizer.thresholds,
        )
        self.assertEqual(default.top_h_tracker.n_updates, 0)

    def test_top_h_round_trip_preserves_adaptive_state(self):
        model = TwoStageMLDynED(
            3, config=small_config(
                decision_mode="top_h", top_h_initial_cardinality=1
            )
        )
        trace = model.predict_detailed([0.0])
        model.learn_one([0.0], [1, 1, 0], prediction_trace=trace)
        restored = TwoStageMLDynED.loads(model.dumps())
        self.assertEqual(restored.top_h_tracker.h, model.top_h_tracker.h)
        np.testing.assert_array_equal(
            restored.predict_detailed([0.2]).prediction,
            model.predict_detailed([0.2]).prediction,
        )

    def test_top_h_is_restricted_to_labels_in_activated_clusters(self):
        model = TwoStageMLDynED(
            4, config=small_config(
                decision_mode="top_h",
                top_h_initial_cardinality=1,
                global_min_effective_samples=6.0,
                nursery_min_label_mass=1.0,
            )
        )
        for index, y in enumerate(
                ([1, 1, 0, 0], [0, 0, 1, 1]) * 3):
            model.learn_one([float(index)], y)
        self.assertEqual(model.partition, ((0, 1), (2, 3)))
        model.top_h_tracker.h = 4

        gate = GateSelection(
            gated_clusters=(1,),
            threshold_clusters=(1,),
            top_r_clusters=(1,),
            r=1,
            threshold=0.5,
            cardinality_mean=1.0,
            cardinality_bound=0.0,
            effective_sample_size=1.0,
        )
        routed = TwoStagePrediction(
            stage1_scores=np.asarray([0.1, 0.9]),
            gate=gate,
            label_probabilities=np.asarray([0.0, 0.0, 0.4, 0.8]),
            combined_scores=np.asarray([0.0, 0.0, 0.36, 0.72]),
        )
        with patch.object(model.model, "score", return_value=routed):
            trace = model.predict_detailed([99.0])

        np.testing.assert_array_equal(trace.prediction, [0, 0, 1, 1])
        self.assertEqual(trace.decision_h, 4)
        self.assertEqual(trace.gate.gated_clusters, (1,))

    def test_top_h_false_negatives_split_activation_and_br_misses(self):
        partition = ((0, 1), (2, 3))
        model = TwoStageLabelClusterModel(4, partition=partition)
        gate = GateSelection(
            gated_clusters=(0,),
            threshold_clusters=(0,),
            top_r_clusters=(0,),
            r=1,
            threshold=0.5,
            cardinality_mean=1.0,
            cardinality_bound=0.0,
            effective_sample_size=1.0,
        )
        result = TwoStagePrediction(
            stage1_scores=np.asarray([0.9, 0.1]),
            gate=gate,
            label_probabilities=np.asarray([0.8, 0.4, 0.0, 0.0]),
            combined_scores=np.asarray([0.72, 0.36, 0.0, 0.0]),
        )
        diagnostic = model.error_diagnostics(
            [1, 1, 1, 0], partition, result,
            prediction=[1, 0, 0, 0],
        )
        self.assertEqual(diagnostic["false_negative_labels"], (1, 2))
        self.assertEqual(diagnostic["activation_missed_labels"], (2,))
        self.assertEqual(diagnostic["br_missed_labels"], (1,))
        self.assertEqual(diagnostic["activation_missed_clusters"], (1,))
        self.assertEqual(diagnostic["scored_labels"], (0, 1))
        self.assertAlmostEqual(diagnostic["label_miss_rate"], 2.0 / 3.0)
        self.assertAlmostEqual(
            diagnostic["activation_label_miss_rate"], 1.0 / 3.0
        )
        self.assertAlmostEqual(diagnostic["br_label_miss_rate"], 1.0 / 3.0)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            TwoStageMLDynED(3, config=small_config(decision_mode="unknown"))

    def test_nonfinite_configuration_and_fractional_time_are_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveTopH(3, decay_rate=np.nan)
        tracker = AdaptiveTopH(3)
        with self.assertRaises(ValueError):
            tracker.update(1, 1.5)


if __name__ == "__main__":
    unittest.main()
