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


class ScriptedADWIN:
    backend = "scripted"

    def __init__(self, fire_at=None, retained_width=1,
                 alarm_estimation=1.0):
        self.fire_at = fire_at
        self.retained_width = retained_width
        self.alarm_estimation = alarm_estimation
        self.values = []
        self.width = 0
        self.estimation = 0.0
        self.acknowledged = False

    def update(self, value):
        self.values.append(float(value))
        self.width = min(len(self.values), self.retained_width)
        if self.fire_at is not None and len(self.values) == self.fire_at:
            self.estimation = self.alarm_estimation
            return True
        return False

    def fresh(self):
        return ScriptedADWIN(retained_width=self.retained_width)

    def acknowledge_change(self):
        self.acknowledged = True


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

    def test_adwin_observes_prequential_hamming_loss_once(self):
        model = TwoStageMLDynED(4, config=small_config())
        detector = ScriptedADWIN(retained_width=10)
        model._adwin_detector = detector

        first = model.predict_detailed([0.0])
        second = model.predict_detailed([0.0])
        np.testing.assert_array_equal(first.prediction, second.prediction)
        first.prediction[:] = [1, 0, 1, 0]
        model.learn_one(
            [0.0], [1, 1, 0, 0], prediction_trace=first,
            record_metrics=False,
        )

        self.assertEqual(detector.values, [0.5])
        self.assertEqual(model.samples_seen, 1)
        self.assertEqual(
            model.diagnostics()["error_decomposition"]["prequential_samples"],
            0,
        )

    def test_adwin_rebuilds_and_retrains_classifiers_and_clusters(self):
        config = small_config(
            enable_global_trigger=False,
            enable_cohesion_trigger=False,
            adwin_retrain_window_size=8,
        )
        model = TwoStageMLDynED(4, config=config)
        initial_regime = ([1, 1, 0, 0], [0, 0, 1, 1]) * 2
        for index, labels in enumerate(initial_regime):
            model.learn_one([float(index % 2)], labels)
        self.assertEqual(model.partition, ((0, 1), (2, 3)))

        old_model = model.model
        old_activation_models = tuple(old_model.activation.models)
        old_label_models = tuple(old_model.stage2.models)
        old_activation_scaler = old_model.activation.feature_scaler
        old_stage2_scaler = old_model.stage2.feature_scaler
        old_version = model.partition_version
        old_partition_changes = model.partition_change_count

        detector = ScriptedADWIN(fire_at=8, retained_width=8)
        model._adwin_detector = detector
        new_regime = ([1, 0, 1, 0], [0, 1, 0, 1]) * 4
        for offset, labels in enumerate(new_regime, start=4):
            model.learn_one([float(offset % 2)], labels)

        self.assertEqual(len(detector.values), 8)
        self.assertIsNot(model.model, old_model)
        self.assertTrue(all(
            learner not in old_activation_models
            for learner in model.model.activation.models
        ))
        self.assertTrue(all(
            learner not in old_label_models
            for learner in model.model.stage2.models
        ))
        self.assertIsNot(
            model.model.activation.feature_scaler, old_activation_scaler
        )
        self.assertIsNot(model.model.stage2.feature_scaler, old_stage2_scaler)
        self.assertEqual(model.partition, ((0, 2), (1, 3)))
        self.assertEqual(model.model.partition, model.partition)
        self.assertEqual(model.model.activation.partition, model.partition)
        self.assertEqual(model.model.activation.n_training_samples, 8)
        self.assertEqual(model.model.stage2.n_training_samples, 8)
        self.assertGreater(model.partition_version, old_version)
        self.assertEqual(
            model.partition_change_count, old_partition_changes + 1
        )
        self.assertEqual(model.samples_seen, 12)

        diagnostics = model.diagnostics()
        adwin = diagnostics["adwin"]
        self.assertEqual(adwin["drifts"], 1)
        self.assertEqual(adwin["retrains"], 1)
        self.assertEqual(adwin["classifier_retrains"], 1)
        self.assertEqual(adwin["cluster_retrains"], 1)
        self.assertEqual(adwin["cluster_partition_changes"], 1)
        self.assertEqual(adwin["last_drift_sample"], 12)
        self.assertEqual(adwin["last_replay_size"], 8)
        self.assertEqual(adwin["replayed_samples"], 8)
        self.assertEqual(adwin["replayed_activators_scored"], 16)
        self.assertGreaterEqual(adwin["replayed_labels_scored"], 0)
        self.assertEqual(
            diagnostics["compute"]["adwin_replayed_activators_scored"],
            16,
        )
        self.assertEqual(adwin["replay_buffer_size"], 8)
        self.assertEqual(adwin["event_history"][0]["new_partition"], [
            [0, 2], [1, 3],
        ])
        self.assertTrue(
            adwin["event_history"][0]["partition_changed"]
        )
        json.dumps(diagnostics, allow_nan=False)

        # The first row after retraining is scored against the rebuilt state,
        # and a stale pre-drift trace cannot be reused accidentally.
        next_trace = model.predict_detailed([0.0])
        self.assertEqual(next_trace.partition_version, model.partition_version)
        model.learn_one(
            [0.0], [1, 0, 1, 0], prediction_trace=next_trace
        )
        self.assertEqual(model.samples_seen, 13)

    def test_adwin_partition_counts_compare_pre_drift_to_final_state(self):
        config = small_config(
            enable_global_trigger=False,
            enable_cohesion_trigger=False,
            adwin_retrain_window_size=4,
        )

        def trained_model():
            current = TwoStageMLDynED(4, config=config)
            for labels in ([1, 1, 0, 0], [0, 0, 1, 1]) * 2:
                current.learn_one([0.0], labels)
            self.assertEqual(current.partition, ((0, 1), (2, 3)))
            return current

        unchanged = trained_model()
        initial_count = unchanged.partition_change_count
        unchanged._adwin_detector = ScriptedADWIN(
            fire_at=4, retained_width=4
        )
        for labels in ([1, 1, 0, 0], [0, 0, 1, 1]) * 2:
            unchanged.learn_one([0.0], labels)
        self.assertEqual(unchanged.partition, ((0, 1), (2, 3)))
        self.assertEqual(unchanged.partition_change_count, initial_count)
        self.assertEqual(
            unchanged.diagnostics()["adwin"]["cluster_partition_changes"],
            0,
        )

        changed = trained_model()
        initial_count = changed.partition_change_count
        changed._adwin_detector = ScriptedADWIN(
            fire_at=4, retained_width=4
        )
        for _ in range(4):
            changed.learn_one([0.0], [1, 1, 1, 1])
        self.assertEqual(changed.partition, ((0, 1, 2, 3),))
        self.assertEqual(changed.partition_change_count, initial_count + 1)
        self.assertEqual(
            changed.diagnostics()["adwin"]["cluster_partition_changes"],
            1,
        )
        self.assertTrue(changed._same_partition_groups(
            ((0, 1), (2, 3)), ((3, 2), (1, 0))
        ))

    def test_adwin_keeps_improved_window_without_retraining_by_default(self):
        model = TwoStageMLDynED(2, config=small_config())
        detector = ScriptedADWIN(
            fire_at=1, retained_width=1, alarm_estimation=0.0
        )
        detector.estimation = 1.0
        detector.width = 4
        model._adwin_detector = detector
        old_model = model.model

        trace = model.predict_detailed([0.0])
        trace.prediction[:] = [1, 1]
        model.learn_one([0.0], [0, 0], prediction_trace=trace)

        self.assertIs(model.model, old_model)
        self.assertTrue(detector.acknowledged)
        self.assertEqual(model.samples_seen, 1)
        self.assertEqual(model.diagnostics()["adwin"]["raw_detections"], 1)
        self.assertEqual(model.adwin_drift_count, 0)

    def test_two_sided_adwin_retrains_on_an_improvement_alarm(self):
        model = TwoStageMLDynED(
            2,
            config=small_config(
                adwin_deterioration_only=False,
                enable_global_trigger=False,
                enable_cohesion_trigger=False,
                adwin_retrain_window_size=1,
            ),
        )
        detector = ScriptedADWIN(
            fire_at=1, retained_width=1, alarm_estimation=0.0
        )
        detector.estimation = 1.0
        detector.width = 4
        model._adwin_detector = detector
        old_model = model.model
        old_activation = tuple(old_model.activation.models)
        old_stage2 = tuple(old_model.stage2.models)

        trace = model.predict_detailed([0.0])
        trace.prediction[:] = [1, 1]
        model.learn_one([0.0], [0, 0], prediction_trace=trace)

        diagnostics = model.diagnostics()["adwin"]
        self.assertEqual(diagnostics["raw_detections"], 1)
        self.assertEqual(diagnostics["drifts"], 1)
        self.assertEqual(diagnostics["classifier_retrains"], 1)
        self.assertEqual(diagnostics["cluster_retrains"], 1)
        self.assertEqual(diagnostics["last_replay_size"], 1)
        self.assertIsNot(model.model, old_model)
        self.assertTrue(all(
            learner not in old_activation
            for learner in model.model.activation.models
        ))
        self.assertTrue(all(
            learner not in old_stage2
            for learner in model.model.stage2.models
        ))
        self.assertFalse(detector.acknowledged)

    def test_adwin_configuration_is_validated(self):
        for overrides in (
            {"adwin_delta": 0.0},
            {"adwin_delta": 1.0},
            {"adwin_delta": np.nan},
            {"adwin_clock": 0},
            {"adwin_clock": 1.5},
            {"adwin_retrain_window_size": 0},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    TwoStageMLDynED(2, config=small_config(**overrides))

    def test_river_adwin_triggers_full_model_retraining(self):
        config = small_config(
            partition_mode="flat",
            enable_global_trigger=False,
            enable_cohesion_trigger=False,
            adwin_delta=0.1,
            adwin_clock=1,
            adwin_retrain_window_size=128,
        )
        model = TwoStageMLDynED(2, config=config)
        old_model = model.model
        for sample_index in range(64):
            features = [float(sample_index % 2)]
            trace = model.predict_detailed(features)
            trace.prediction[:] = [0, 0]
            model.learn_one(
                features, [0, 0], prediction_trace=trace,
                record_metrics=False,
            )
        for sample_index in range(128):
            features = [float(sample_index % 2)]
            trace = model.predict_detailed(features)
            trace.prediction[:] = [1, 1]
            model.learn_one(
                features, [0, 0], prediction_trace=trace,
                record_metrics=False,
            )
            if model.adwin_drift_count:
                break

        adwin = model.diagnostics()["adwin"]
        self.assertEqual(adwin["backend"], "river")
        self.assertEqual(adwin["drifts"], 1)
        self.assertEqual(adwin["classifier_retrains"], 1)
        self.assertEqual(adwin["cluster_retrains"], 1)
        self.assertGreater(adwin["last_drift_sample"], 64)
        self.assertLessEqual(adwin["last_drift_sample"], 192)
        self.assertGreater(adwin["last_replay_size"], 0)
        self.assertLessEqual(adwin["last_replay_size"], 128)
        self.assertIsNot(model.model, old_model)


if __name__ == "__main__":
    unittest.main()
