import json
import unittest

import numpy as np

from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_score_thresholds import ScoreThresholdOptimizer
from dyned_two_stage import OnlineSparseRMSScaler, TwoStageLabelClusterModel


def small_config(**overrides):
    values = dict(
        cooccurrence_decay=0.0,
        global_min_effective_samples=4.0,
        cohesion_min_effective_samples=3.0,
        cluster_method="greedy_modularity",
        threshold_min_samples=2,
        threshold_update_frequency=2,
        threshold_history_size=5,
        random_state=7,
    )
    values.update(overrides)
    return TwoStageConfig(**values)


class ScoreThresholdOptimizerTests(unittest.TestCase):
    def test_nonfinite_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            ScoreThresholdOptimizer(2, fbeta=np.nan)
        with self.assertRaises(ValueError):
            ScoreThresholdOptimizer(2, initial_threshold=np.inf)

    def test_history_floor_and_targets_are_strict(self):
        optimizer = ScoreThresholdOptimizer(
            n_labels=2, history_size=1, min_samples=2,
            update_frequency=2,
        )
        self.assertGreaterEqual(optimizer.history_size, 200)
        optimizer.observe([0.4, 0.2], [1, 0])
        optimizer.observe([0.7, 0.8], [1, 1])
        self.assertEqual(optimizer.optimization_attempts, 1)

        with self.assertRaises(ValueError):
            optimizer.observe([0.1, 0.2], [2, 0])
        with self.assertRaises(ValueError):
            optimizer.observe([0.1, 0.2], [np.nan, 0])

    def test_partition_change_discards_scores_not_thresholds(self):
        optimizer = ScoreThresholdOptimizer(
            n_labels=2, min_samples=2, update_frequency=100
        )
        optimizer.thresholds[:] = [0.25, 0.75]
        optimizer.observe([0.2, 0.8], [0, 1])
        optimizer.on_partition_change()
        self.assertEqual(optimizer.diagnostics()["history_size"], 0)
        np.testing.assert_array_equal(optimizer.thresholds, [0.25, 0.75])

class TwoStageFacadeTests(unittest.TestCase):
    def test_fractional_label_count_is_rejected(self):
        with self.assertRaises(ValueError):
            TwoStageMLDynED(3.9)

    def test_removed_feature_microcluster_options_are_not_accepted(self):
        removed = (
            "feature_decay",
            "stage1_neighbors",
            "mature_microcluster_weight",
            "microcluster_radius",
            "binary_features",
            "standardize_features",
            "radius_calibration_samples",
            "radius_quantile",
            "distance_weighting",
            "microcluster_prune_weight",
            "feature_scaler_decay",
            "hard_gate",
        )
        self.assertTrue(
            set(removed).isdisjoint(TwoStageConfig.__dataclass_fields__)
        )
        for name in removed:
            with self.subTest(name=name):
                with self.assertRaises(TypeError):
                    TwoStageConfig(**{name: 0})

    def test_public_facade_uses_direct_cluster_activation(self):
        model = TwoStageMLDynED(2, config=small_config())
        model.learn_one([0.0], [1, 0])

        self.assertFalse(hasattr(model.model, "stage1"))
        self.assertTrue(hasattr(model.model, "gate_tracker"))
        self.assertTrue(model.model.stage2.conditional_training)
        self.assertEqual(len(model.model.activation.models), len(model.partition))

    def test_activation_and_stage2_use_independent_sparse_safe_scalers(self):
        model = TwoStageMLDynED(2, config=small_config())
        self.assertEqual(model.config.activation_preprocessing, "sparse_rms")
        self.assertIsInstance(
            model.model.activation.feature_scaler, OnlineSparseRMSScaler
        )
        self.assertEqual(
            model.model.activation.feature_scaler.decay_rate, 0.0
        )
        self.assertEqual(
            model.model.activation.feature_scaler.scale_floor, 0.01
        )
        self.assertEqual(model.config.stage2_preprocessing, "sparse_rms")
        self.assertIsInstance(
            model.model.stage2.feature_scaler, OnlineSparseRMSScaler
        )
        self.assertEqual(model.model.stage2.feature_scaler.decay_rate, 0.0)
        self.assertEqual(model.model.stage2.feature_scaler.scale_floor, 0.01)
        self.assertIsNot(
            model.model.activation.feature_scaler,
            model.model.stage2.feature_scaler,
        )
        self.assertTrue(model.model.stage2.conditional_training)
        model.learn_one([1.0, 0.0], [1, 0])
        self.assertEqual(model.model.activation.feature_scaler.last_timestamp, 1)
        self.assertEqual(model.model.stage2.feature_scaler.last_timestamp, 1)

    def test_cold_start_scores_are_joint_activation_br_probabilities(self):
        partition = ((0,), (1,))
        model = TwoStageLabelClusterModel(
            2,
            partition=partition,
            activation_kwargs={"preprocessing": "none"},
            stage2_kwargs={"preprocessing": "none"},
        )
        result = model.score([0.0], partition)

        np.testing.assert_array_equal(result.stage1_scores, [0.5, 0.5])
        self.assertEqual(result.gate.gated_clusters, (0, 1))
        np.testing.assert_array_equal(result.label_probabilities, [0.5, 0.5])
        np.testing.assert_array_equal(result.combined_scores, [0.25, 0.25])

    def test_prequential_api_and_diagnostics(self):
        model = TwoStageMLDynED(4, config=small_config())
        x = np.array([0.2, -0.1])
        trace = model.predict_detailed(x)
        np.testing.assert_array_equal(trace.stage1_scores, [1.0])
        self.assertEqual(trace.gate.gated_clusters, (0,))
        self.assertEqual(trace.prediction.shape, (4,))
        self.assertEqual(trace.combined_scores.shape, (4,))

        model.learn_one(x, [1, 1, 0, 0], prediction_trace=trace)
        diagnostics = model.diagnostics()
        self.assertEqual(model.samples_seen, 1)
        self.assertIn("global_trigger", diagnostics["partition_manager"])
        self.assertIn("error_decomposition", diagnostics)
        self.assertIn("labels_trained", diagnostics["compute"])
        self.assertEqual(diagnostics["error_decomposition"]["missed_labels"], 0)
        self.assertIn(
            "activation_missed_labels", diagnostics["error_decomposition"]
        )
        self.assertIn("br_missed_labels", diagnostics["error_decomposition"])
        self.assertEqual(diagnostics["compute"]["activators_scored"], 1)
        self.assertEqual(diagnostics["compute"]["activators_trained"], 1)
        self.assertEqual(diagnostics["compute"]["labels_scored"], 4)
        self.assertEqual(diagnostics["compute"]["labels_trained"], 4)
        json.dumps(diagnostics, allow_nan=False)

    def test_configuration_is_immutable_after_construction(self):
        config = small_config()
        model = TwoStageMLDynED(3, config=config)
        with self.assertRaises(AttributeError):
            config.stage2_learning_rate = 0.99
        self.assertEqual(
            model.model.stage2.models[0].learning_rate,
            config.stage2_learning_rate,
        )
        self.assertEqual(
            model.model.activation.models[0].learning_rate,
            config.activation_learning_rate,
        )

    def test_warmup_builds_dependency_partition(self):
        model = TwoStageMLDynED(4, config=small_config())
        labels = ([1, 1, 0, 0], [0, 0, 1, 1]) * 3
        for index, y in enumerate(labels):
            x = [float(index % 2), float(index)]
            trace = model.predict_detailed(x)
            model.learn_one(x, y, prediction_trace=trace)

        parts = {frozenset(part) for part in model.partition}
        self.assertEqual(
            parts, {frozenset((0, 1)), frozenset((2, 3))}
        )
        self.assertGreaterEqual(model.partition_change_count, 1)
        self.assertGreaterEqual(model.partition_version, 1)
        self.assertEqual(model.model.activation.partition, model.partition)
        self.assertEqual(len(model.model.activation.models), len(model.partition))

    def test_flat_ablation_keeps_single_partition(self):
        model = TwoStageMLDynED(
            4, config=small_config(partition_mode="flat")
        )
        for index, y in enumerate(([1, 1, 0, 0], [0, 0, 1, 1]) * 4):
            model.learn_one([float(index)], y)
        self.assertEqual(model.partition, ((0, 1, 2, 3),))
        self.assertEqual(model.partition_change_count, 0)

    def test_forced_interval_can_exit_pair_starved_warmup(self):
        model = TwoStageMLDynED(
            3,
            config=small_config(
                global_min_effective_samples=1000.0,
                forced_recluster_interval=3,
            ),
        )
        for index in range(4):
            model.learn_one([float(index)], [1, 0, 0])
        self.assertFalse(model.diagnostics()["partition_manager"]["warmup"])
        self.assertEqual(model.partition, ((0,), (1,), (2,)))
        self.assertEqual(model.drift_count, 0)

        singleton = TwoStageMLDynED(
            1,
            config=small_config(
                global_min_effective_samples=1000.0,
                forced_recluster_interval=3,
            ),
        )
        for index in range(4):
            singleton.learn_one([float(index)], [0])
        # Warm-up completion deliberately resets a never-positive nursery
        # learner after those unconditional negative updates.
        self.assertIsNone(singleton.model.stage2.models[0].weights)
        self.assertEqual(singleton.model.stage2.models[0].bias, 0.0)

    def test_unseen_warmup_label_enters_fresh_nursery_singleton(self):
        model = TwoStageMLDynED(
            3,
            config=small_config(
                global_min_effective_samples=2.0,
                cohesion_min_effective_samples=100.0,
                nursery_min_label_mass=2.0,
            ),
        )
        model.learn_one([0.0], [1, 1, 0])
        model.learn_one([0.0], [1, 1, 0])
        self.assertIn((2,), model.partition)
        self.assertIsNone(model.model.stage2.models[2].weights)
        self.assertEqual(
            model.partition_manager.diagnostics["nursery_labels"], (2,)
        )
        model.learn_one([1.0], [0, 0, 1])
        self.assertGreater(model.model.stage2.models[2].bias, 0.0)
        self.assertEqual(
            model.partition_manager.diagnostics["nursery_labels"], (2,)
        )

    def test_stage2_training_is_conditional_after_partitioning(self):
        model = TwoStageMLDynED(4, config=small_config())
        for index, y in enumerate(([1, 1, 0, 0], [0, 0, 1, 1]) * 3):
            model.learn_one([index, index % 2], y)
        before = [learner.weights.copy() for learner in model.model.stage2.models]

        model.learn_one([9.0, 0.0], [1, 0, 0, 0])
        after = [learner.weights for learner in model.model.stage2.models]
        self.assertFalse(np.array_equal(after[0], before[0]))
        self.assertFalse(np.array_equal(after[1], before[1]))
        np.testing.assert_array_equal(after[2], before[2])
        np.testing.assert_array_equal(after[3], before[3])
        self.assertTrue(model.model.stage2.conditional_training)

    def test_flat_partition_scores_are_binary_relevance_scores(self):
        config = small_config(global_min_effective_samples=1000.0)
        model = TwoStageMLDynED(3, config=config)
        for x, y in [([0.0, 1.0], [1, 0, 0]),
                     ([1.0, 0.0], [0, 1, 0]),
                     ([1.0, 1.0], [1, 0, 1])]:
            model.learn_one(x, y)

        x = np.array([0.25, 0.75])
        trace = model.predict_detailed(x)
        flat_scores = model.model.stage2.predict_proba(x)
        np.testing.assert_array_equal(trace.stage1_scores, [1.0])
        np.testing.assert_array_equal(trace.combined_scores, flat_scores)

    def test_all_zero_target_trains_every_negative_label(self):
        model = TwoStageMLDynED(
            3, config=small_config(global_min_effective_samples=1000.0)
        )
        model.learn_one([1.0], [0, 0, 0])
        self.assertTrue(all(
            learner.bias < 0.0 for learner in model.model.stage2.models
        ))
        self.assertTrue(model.model.stage2.conditional_training)

    def test_invalid_dense_targets_are_rejected(self):
        model = TwoStageMLDynED(3, config=small_config())
        with self.assertRaises(ValueError):
            model.learn_one([0.0], [0, 2, 0])
        with self.assertRaises(ValueError):
            model.learn_one([0.0], [0, np.nan, 0])


if __name__ == "__main__":
    unittest.main()
