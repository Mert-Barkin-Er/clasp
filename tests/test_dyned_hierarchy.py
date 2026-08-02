import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_score_thresholds import ScoreThresholdOptimizer
from dyned_two_stage import TwoStageLabelClusterModel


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

    def test_history_is_independent_serializable_and_strict(self):
        optimizer = ScoreThresholdOptimizer(
            n_labels=2, history_size=1, min_samples=2,
            update_frequency=2,
        )
        self.assertGreaterEqual(optimizer.history_size, 200)
        optimizer.observe([0.4, 0.2], [1, 0])
        optimizer.observe([0.7, 0.8], [1, 1])
        self.assertEqual(optimizer.optimization_attempts, 1)

        state = optimizer.state_dict()
        json.dumps(state)
        restored = ScoreThresholdOptimizer.from_state_dict(state)
        np.testing.assert_array_equal(restored.thresholds, optimizer.thresholds)
        self.assertEqual(restored.diagnostics(), optimizer.diagnostics())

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

    def test_corrupt_threshold_state_is_rejected_atomically(self):
        optimizer = ScoreThresholdOptimizer(2)
        original = optimizer.state_dict()
        corrupt = dict(original)
        corrupt["thresholds"] = [0.5, float("nan")]
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(corrupt)
        self.assertEqual(optimizer.state_dict(), original)

        corrupt = dict(original)
        corrupt["score_history"] = [[0.2, 0.3]]
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(corrupt)

        corrupt = dict(original)
        corrupt["min_samples"] = -7
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(corrupt)

        corrupt = dict(original)
        corrupt["total_observations"] = 3.9
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(corrupt)
        self.assertEqual(optimizer.state_dict(), original)


class TwoStageFacadeTests(unittest.TestCase):
    def test_nonfinite_configuration_is_rejected_before_state_is_built(self):
        with self.assertRaises(ValueError):
            TwoStageMLDynED(3.9)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, cooccurrence_decay=np.nan)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_learning_rate=np.inf)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_scaler_decay=np.inf)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_scaler_clip=0.0)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_scaler_floor=0.0)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_preprocessing="invalid")
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage2_preprocessing="shared")
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, activation_learning_rate=np.inf)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, activation_scaler_decay=np.inf)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, activation_scaler_clip=0.0)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, activation_scaler_floor=0.0)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, activation_preprocessing="shared")
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, gate_threshold=1.1)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, gate_margin=-1)
        with self.assertRaises(ValueError):
            TwoStageMLDynED(2, stage_coupling_gamma=1.1)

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

    def test_public_facade_has_no_feature_microcluster_state(self):
        with patch(
            "dyned_two_stage.Stage1MicroClusterPredictor.__init__",
            side_effect=AssertionError("feature micro-clusters were constructed"),
        ), patch(
            "dyned_two_stage.Stage1MicroClusterPredictor.train",
            side_effect=AssertionError("feature micro-clusters were updated"),
        ):
            model = TwoStageMLDynED(2, config=small_config())
            model.learn_one([0.0], [1, 0])

        self.assertIs(model.model.stage1, model.model.activation)
        self.assertTrue(hasattr(model.model, "gate_tracker"))
        self.assertTrue(model.model.stage2.conditional_training)
        self.assertEqual(
            model.model.activation.diagnostics()["kind"],
            "online_logistic_cluster_activation",
        )
        self.assertFalse(model.diagnostics()["feature_microclusters_enabled"])
        self.assertFalse(
            model.diagnostics()["model"]["feature_microclusters_enabled"]
        )

    def test_activation_and_stage2_use_independent_sparse_safe_scalers(self):
        model = TwoStageMLDynED(2, config=small_config())
        self.assertEqual(model.config.activation_preprocessing, "sparse_rms")
        self.assertEqual(model.model.activation.preprocessing, "sparse_rms")
        self.assertEqual(
            model.model.activation.feature_scaler.decay_rate, 0.0
        )
        self.assertEqual(
            model.model.activation.feature_scaler.scale_floor, 0.01
        )
        self.assertEqual(model.config.stage2_preprocessing, "sparse_rms")
        self.assertEqual(model.model.stage2_input_source, "raw")
        self.assertEqual(model.model.stage2.preprocessing, "sparse_rms")
        self.assertEqual(model.model.stage2.feature_scaler.decay_rate, 0.0)
        self.assertEqual(model.model.stage2.feature_scaler.scale_floor, 0.01)
        self.assertIsNot(
            model.model.activation.feature_scaler,
            model.model.stage2.feature_scaler,
        )
        self.assertTrue(model.model.stage2.conditional_training)
        model.learn_one([1.0, 0.0], [1, 0])
        self.assertEqual(model.model.activation.feature_scaler.n_updates, 1)
        self.assertEqual(model.model.stage2.feature_scaler.n_updates, 1)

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
        self.assertEqual(len(model.predict(x)), 4)
        self.assertEqual(model.predict_scores(x).shape, (4,))

        model.learn_one(x, [1, 1, 0, 0], prediction_trace=trace)
        diagnostics = model.diagnostics()
        self.assertEqual(diagnostics["samples_seen"], 1)
        self.assertIn("global_trigger", diagnostics["partition_manager"])
        self.assertIn("error_decomposition", diagnostics)
        self.assertIn("labels_trained", diagnostics["compute"])
        self.assertFalse(diagnostics["feature_microclusters_enabled"])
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
            prediction = model.predict(x)
            model.learn_one(x, y, y_pred=prediction)

        parts = {frozenset(part) for part in model.partition}
        self.assertEqual(
            parts, {frozenset((0, 1)), frozenset((2, 3))}
        )
        self.assertGreaterEqual(model.partition_change_count, 1)
        self.assertGreaterEqual(model.partition_version, 1)
        self.assertTrue(
            np.all(model.model.stage2.migration_counts >= 1)
        )
        self.assertEqual(model.model.activation.partition, model.partition)
        self.assertGreaterEqual(
            model.model.activation.diagnostics()["partition_changes"], 1
        )

    def test_flat_ablation_keeps_single_partition(self):
        model = TwoStageMLDynED(
            4, config=small_config(partition_mode="flat")
        )
        for index, y in enumerate(([1, 1, 0, 0], [0, 0, 1, 1]) * 4):
            model.learn_one([float(index)], y)
        self.assertEqual(model.partition, ((0, 1, 2, 3),))
        self.assertEqual(model.partition_change_count, 0)
        self.assertEqual(model.diagnostics()["nursery"]["labels"], [])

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
        self.assertEqual(singleton.model.stage2.total_model_updates, 4)
        # Warm-up completion deliberately resets a never-positive nursery
        # learner after those unconditional negative updates.
        self.assertEqual(singleton.model.stage2.models[0].n_updates, 0)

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
        self.assertEqual(model.model.stage2.models[2].n_updates, 0)
        self.assertEqual(model.diagnostics()["nursery"]["labels"], [2])
        model.learn_one([1.0], [0, 0, 1])
        self.assertEqual(model.model.stage2.models[2].positive_updates, 1)
        self.assertEqual(model.diagnostics()["nursery"]["labels"], [2])
        model.force_recluster()
        self.assertIn((2,), model.partition)
        model.learn_one([1.0], [0, 0, 1])
        self.assertEqual(model.diagnostics()["nursery"]["ready_labels"], [2])
        model.force_recluster()
        self.assertEqual(model.diagnostics()["nursery"]["labels"], [])

    def test_stage2_training_is_conditional_after_partitioning(self):
        model = TwoStageMLDynED(4, config=small_config())
        for index, y in enumerate(([1, 1, 0, 0], [0, 0, 1, 1]) * 3):
            model.learn_one([index, index % 2], y)
        before = [learner.n_updates for learner in model.model.stage2.models]

        model.learn_one([9.0, 0.0], [1, 0, 0, 0])
        after = [learner.n_updates for learner in model.model.stage2.models]
        self.assertEqual(after[:2], [count + 1 for count in before[:2]])
        self.assertEqual(after[2:], before[2:])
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
        self.assertEqual(
            [learner.negative_updates for learner in model.model.stage2.models],
            [1, 1, 1],
        )
        self.assertTrue(model.model.stage2.conditional_training)

    def test_round_trip_serialization_continues_exactly(self):
        model = TwoStageMLDynED(3, config=small_config())
        model.learn_one([0.0, 1.0], [1, 0, 0])
        restored = TwoStageMLDynED.loads(model.dumps())
        x = [0.2, 0.8]
        np.testing.assert_array_equal(
            restored.predict_scores(x), model.predict_scores(x)
        )
        self.assertEqual(restored.samples_seen, model.samples_seen)
        self.assertEqual(
            restored.architecture_version,
            TwoStageMLDynED.ARCHITECTURE_VERSION,
        )
        self.assertTrue(restored.model.stage2.conditional_training)
        self.assertEqual(
            restored.model.activation.partition,
            model.model.activation.partition,
        )
        self.assertEqual(
            restored.model.activation.n_training_samples,
            model.model.activation.n_training_samples,
        )
        for restored_activator, activator in zip(
                restored.model.activation.models,
                model.model.activation.models):
            self.assertEqual(restored_activator.bias, activator.bias)
            np.testing.assert_array_equal(
                restored_activator.weights, activator.weights
            )
        self.assertEqual(
            restored.model.gate_tracker.diagnostics(len(restored.partition)),
            model.model.gate_tracker.diagnostics(len(model.partition)),
        )

    def test_nondefault_stage2_scaler_state_survives_round_trip(self):
        model = TwoStageMLDynED(
            3,
            config=small_config(
                activation_preprocessing="sparse_rms",
                activation_scaler_decay=0.003,
                activation_scaler_clip=4.0,
                activation_scaler_floor=0.03,
                stage2_preprocessing="sparse_rms",
                stage2_scaler_decay=0.002,
                stage2_scaler_clip=5.0,
                stage2_scaler_floor=0.02,
            ),
        )
        model.learn_one([0.0, 1.0], [1, 0, 0])
        restored = TwoStageMLDynED.loads(model.dumps())
        self.assertEqual(restored.config.activation_scaler_decay, 0.003)
        self.assertEqual(restored.config.activation_scaler_clip, 4.0)
        self.assertEqual(restored.config.activation_scaler_floor, 0.03)
        self.assertEqual(
            restored.model.activation.preprocessing, "sparse_rms"
        )
        self.assertEqual(
            restored.model.activation.feature_scaler.decay_rate, 0.003
        )
        self.assertEqual(
            restored.model.activation.feature_scaler.scale_floor, 0.03
        )
        np.testing.assert_array_equal(
            restored.model.activation.feature_scaler.feature_scale,
            model.model.activation.feature_scaler.feature_scale,
        )
        np.testing.assert_array_equal(
            restored.model.activation.feature_scaler.binary_reference,
            model.model.activation.feature_scaler.binary_reference,
        )
        self.assertEqual(restored.config.stage2_scaler_decay, 0.002)
        self.assertEqual(restored.config.stage2_scaler_clip, 5.0)
        self.assertEqual(restored.config.stage2_scaler_floor, 0.02)
        self.assertEqual(restored.model.stage2.preprocessing, "sparse_rms")
        self.assertEqual(
            restored.model.stage2.feature_scaler.decay_rate, 0.002
        )
        self.assertEqual(
            restored.model.stage2.feature_scaler.scale_floor, 0.02
        )
        np.testing.assert_array_equal(
            restored.model.stage2.feature_scaler.feature_scale,
            model.model.stage2.feature_scaler.feature_scale,
        )
        np.testing.assert_array_equal(
            restored.model.stage2.feature_scaler.scaled_sum_sq,
            model.model.stage2.feature_scaler.scaled_sum_sq,
        )
        np.testing.assert_array_equal(
            restored.model.stage2.feature_scaler.binary_seen,
            model.model.stage2.feature_scaler.binary_seen,
        )
        np.testing.assert_array_equal(
            restored.model.stage2.feature_scaler.binary_reference,
            model.model.stage2.feature_scaler.binary_reference,
        )
        np.testing.assert_array_equal(
            restored.model.stage2.feature_scaler.binary_mismatch_mass,
            model.model.stage2.feature_scaler.binary_mismatch_mass,
        )
        for x, y in (
            ([0.2, 0.8], [0, 1, 0]),
            ([0.9, 0.1], [0, 0, 1]),
        ):
            np.testing.assert_array_equal(
                restored.predict_scores(x), model.predict_scores(x)
            )
            restored.learn_one(x, y)
            model.learn_one(x, y)
        np.testing.assert_array_equal(
            restored.predict_scores([0.4, 0.6]),
            model.predict_scores([0.4, 0.6]),
        )

    def test_legacy_feature_cluster_checkpoint_is_rejected(self):
        model = TwoStageMLDynED(3, config=small_config())
        model.learn_one([0.0, 1.0], [1, 0, 0])
        del model.architecture_version
        payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
        with self.assertRaisesRegex(
            ValueError, "feature-micro-cluster checkpoints"
        ):
            TwoStageMLDynED.loads(payload)

    def test_ungated_v1_checkpoint_is_rejected(self):
        model = TwoStageMLDynED(3, config=small_config())
        model.architecture_version = "no_feature_clusters_v1"
        payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
        with self.assertRaisesRegex(ValueError, "ungated checkpoints"):
            TwoStageMLDynED.loads(payload)

    def test_checkpoint_with_unconditional_stage2_is_rejected(self):
        model = TwoStageMLDynED(3, config=small_config())
        model.model.stage2.conditional_training = False
        payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
        with self.assertRaisesRegex(ValueError, "unconditional stage-2"):
            TwoStageMLDynED.loads(payload)

    def test_callback_state_can_be_serialized(self):
        seen = []
        callback = lambda label, learner: seen.append(label)
        model = TwoStageMLDynED(
            3, config=small_config(),
            stage2_drift_response=callback,
        )
        restored = TwoStageMLDynED.loads(model.dumps())
        self.assertIsNone(restored.model.stage2.drift_response)
        self.assertTrue(restored.serialization_callback_omitted)
        rebound = TwoStageMLDynED.loads(
            model.dumps(), stage2_drift_response=callback
        )
        self.assertIs(rebound.model.stage2.drift_response, callback)

    def test_invalid_dense_targets_are_rejected(self):
        model = TwoStageMLDynED(3, config=small_config())
        with self.assertRaises(ValueError):
            model.learn_one([0.0], [0, 2, 0])
        with self.assertRaises(ValueError):
            model.learn_one([0.0], [0, np.nan, 0])


if __name__ == "__main__":
    unittest.main()
