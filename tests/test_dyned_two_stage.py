import pickle
import unittest

import numpy as np

from dyned_two_stage import (
    DecayedMean,
    GateSelection,
    GateWidthTracker,
    OnlineBinaryRelevance,
    OnlineClusterActivation,
    OnlineFeatureStandardizer,
    OnlineRMSScaler,
    OnlineSparseRMSScaler,
    Stage1MicroClusterPredictor,
    TwoStageLabelClusterModel,
    TwoStagePrediction,
    combine_two_stage_scores,
    normalize_partition,
    positive_label_mask,
)


class StandardizerTests(unittest.TestCase):
    def test_transform_is_read_only_and_update_uses_past_state(self):
        scaler = OnlineFeatureStandardizer(n_features=2, decay_rate=0.0)
        np.testing.assert_array_equal(scaler.transform([3.0, 4.0]), [3.0, 4.0])
        scaler.update([1.0, 2.0], timestamp=1)
        before = pickle.dumps(scaler)
        np.testing.assert_array_equal(scaler.transform([3.0, 4.0]), [2.0, 2.0])
        self.assertEqual(before, pickle.dumps(scaler))

        scaler.update([3.0, 6.0], timestamp=2)
        mean, variance = scaler.mean_variance()
        np.testing.assert_allclose(mean, [2.0, 4.0])
        np.testing.assert_allclose(variance, [1.0, 4.0])
        self.assertEqual(scaler.diagnostics()["decay_rate"], 0.0)

    def test_decayed_mean_effective_sample_size_and_bound(self):
        tracker = DecayedMean(decay_rate=0.0, delta=0.05)
        tracker.update(0.0, 1)
        tracker.update(1.0, 2)
        self.assertAlmostEqual(tracker.mean, 0.5)
        self.assertAlmostEqual(tracker.effective_sample_size, 2.0)
        expected = np.sqrt(np.log(20.0) / 4.0)
        self.assertAlmostEqual(tracker.hoeffding_bound(), expected)

    def test_rms_scaler_is_cumulative_read_only_and_preserves_zeros(self):
        scaler = OnlineRMSScaler(
            n_features=2, decay_rate=0.0, clip_value=10.0
        )
        scaler.update([3.0, 0.0], timestamp=1)
        before = pickle.dumps(scaler)
        np.testing.assert_allclose(scaler.transform([6.0, 0.0]), [2.0, 0.0])
        self.assertEqual(before, pickle.dumps(scaler))

        scaler.update([0.0, 4.0], timestamp=2)
        np.testing.assert_allclose(
            scaler.transform([3.0, 4.0]),
            [np.sqrt(2.0), np.sqrt(2.0)],
        )
        self.assertEqual(scaler.weight, 2.0)
        self.assertEqual(scaler.diagnostics()["kind"], "rms")

    def test_rms_scaler_clips_and_rejects_invalid_configuration(self):
        scaler = OnlineRMSScaler(n_features=2, clip_value=3.0)
        np.testing.assert_array_equal(
            scaler.transform([100.0, -100.0]), [3.0, -3.0]
        )
        with self.assertRaises(ValueError):
            OnlineRMSScaler(decay_rate=np.nan)
        with self.assertRaises(ValueError):
            OnlineRMSScaler(clip_value=0.0)
        with self.assertRaises(ValueError):
            OnlineRMSScaler(scale_floor=0.0)

        floored = OnlineRMSScaler(
            n_features=1, scale_floor=0.1, clip_value=None
        )
        floored.update([0.001], timestamp=1)
        np.testing.assert_allclose(floored.transform([0.001]), [0.01])

    def test_rms_scaler_is_finite_at_float_max(self):
        maximum = np.finfo(np.float64).max
        scaler = OnlineRMSScaler(n_features=1)
        scaler.update([maximum], timestamp=1)
        transformed = scaler.transform([maximum])
        self.assertTrue(np.all(np.isfinite(transformed)))
        np.testing.assert_allclose(transformed, [1.0])

    def test_rms_scaler_preserves_representable_extreme_decay_history(self):
        scaler = OnlineRMSScaler(
            n_features=1, decay_rate=1.0, clip_value=None
        )
        maximum = np.finfo(np.float64).max
        scaler.update([maximum], timestamp=1)
        scaler.update([1.0], timestamp=2001)
        transformed = scaler.transform([1.0])
        expected = 1.0 / (maximum * (2.0 ** -1000))
        self.assertTrue(np.all(np.isfinite(transformed)))
        np.testing.assert_allclose(transformed, [expected])

    def test_rms_scaler_saturates_division_before_output_clipping(self):
        scaler = OnlineRMSScaler(n_features=1, clip_value=10.0)
        scaler.update([0.0], timestamp=1)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            transformed = scaler.transform([np.finfo(np.float64).max])
        np.testing.assert_array_equal(transformed, [10.0])

    def test_rms_scaler_rejects_invalid_feature_dimensions(self):
        with self.assertRaises(ValueError):
            OnlineRMSScaler(n_features=1.9)
        with self.assertRaises(ValueError):
            OnlineRMSScaler(n_features=-1)
        with self.assertRaises(ValueError):
            OnlineBinaryRelevance(2, n_features=1.9)

    def test_sparse_rms_canonicalizes_binary_reference_without_densifying(self):
        scaler = OnlineSparseRMSScaler(n_features=3)
        scaler.update([1.0, 0.0, 1.0], timestamp=1)
        np.testing.assert_array_equal(
            scaler.transform([1.0, 0.0, 1.0]), [0.0, 0.0, 0.0]
        )
        np.testing.assert_array_equal(
            scaler.transform([0.0, 0.0, 1.0]), [-10.0, 0.0, 0.0]
        )
        diagnostic = scaler.diagnostics()
        self.assertEqual(diagnostic["kind"], "sparse_rms")
        self.assertEqual(diagnostic["binary_feature_count"], 3)
        self.assertEqual(diagnostic["inverted_binary_feature_count"], 2)

    def test_sparse_rms_falls_back_to_raw_rms_on_current_nonbinary_value(self):
        scaler = OnlineSparseRMSScaler(
            n_features=1, scale_floor=0.01, clip_value=10.0
        )
        scaler.update([1.0], timestamp=1)
        np.testing.assert_allclose(scaler.transform([2.0]), [2.0])
        before = pickle.dumps(scaler)
        scaler.transform([2.0])
        self.assertEqual(before, pickle.dumps(scaler))
        scaler.update([2.0], timestamp=2)
        self.assertFalse(bool(scaler.binary_seen[0]))
        np.testing.assert_allclose(
            scaler.transform([2.0]), [2.0 / np.sqrt(2.5)]
        )

    def test_sparse_rms_binary_mass_uses_the_same_lazy_decay(self):
        scaler = OnlineSparseRMSScaler(
            n_features=1, decay_rate=1.0, clip_value=None
        )
        scaler.update([1.0], timestamp=1)
        scaler.update([0.0], timestamp=2)
        self.assertAlmostEqual(scaler.weight, 1.5)
        self.assertAlmostEqual(scaler.binary_mismatch_mass[0], 1.0)
        np.testing.assert_allclose(
            scaler.transform([0.0]), [-np.sqrt(1.5)]
        )

    def test_sparse_rms_binary_reference_never_flips(self):
        scaler = OnlineSparseRMSScaler(
            n_features=1, clip_value=None
        )
        scaler.update([1.0], timestamp=1)
        np.testing.assert_array_equal(scaler.transform([1.0]), [0.0])
        scaler.update([0.0], timestamp=2)
        np.testing.assert_array_equal(scaler.transform([1.0]), [0.0])
        scaler.update([1.0], timestamp=3)
        np.testing.assert_array_equal(scaler.transform([1.0]), [0.0])
        np.testing.assert_array_equal(scaler.binary_reference, [1.0])


class Stage1Tests(unittest.TestCase):
    def test_scaler_decay_is_independent_from_microcluster_decay(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            2, partition=partition, decay_rate=1.0,
            standardizer_decay=0.0, mature_weight=0.0, theta=100.0,
        )
        stage1.train([0.0], [1, 0], partition)
        stage1.train([2.0], [0, 1], partition)

        self.assertEqual(stage1.decay_rate, 1.0)
        self.assertEqual(stage1.standardizer.decay_rate, 0.0)
        self.assertEqual(stage1.standardizer.weight, 2.0)
        self.assertAlmostEqual(stage1.micro_clusters[0].weight, 1.5)
        diagnostics = stage1.diagnostics()
        self.assertEqual(diagnostics["feature_decay"], 1.0)
        self.assertEqual(diagnostics["feature_scaler_decay"], 0.0)

    def test_direct_stage1_default_retains_legacy_decay_coupling(self):
        stage1 = Stage1MicroClusterPredictor(2, decay_rate=0.25)
        self.assertEqual(stage1.decay_rate, 0.25)
        self.assertEqual(stage1.standardizer.decay_rate, 0.25)

    def test_nonfinite_scaler_decay_is_rejected(self):
        with self.assertRaises(ValueError):
            Stage1MicroClusterPredictor(2, standardizer_decay=np.nan)
        with self.assertRaises(ValueError):
            Stage1MicroClusterPredictor(2, standardizer_decay=np.inf)

    def test_default_prediction_decay_uses_next_arrival_timestamp(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            2, partition=partition, decay_rate=1.0,
            mature_weight=0.75, theta=1.0, standardize=False,
        )
        stage1.train([0.0], [1, 0], partition)
        np.testing.assert_array_equal(
            stage1.predict_scores([0.0], partition), [0.0, 0.0]
        )

    def test_nearest_mature_cluster_scores_are_normalized(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=0.0,
            k_neighbors=1,
            mature_weight=1.0,
            theta=0.01,
            binary_features=True,
        )
        stage1.train([0.0], [1, 0], partition)
        stage1.train([10.0], [0, 1], partition)

        np.testing.assert_allclose(stage1.predict_scores([0.0], partition), [1.0, 0.0])
        np.testing.assert_allclose(stage1.predict_scores([10.0], partition), [0.0, 1.0])
        scores = stage1.predict_scores([5.0], partition)
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_neighbor_weights_are_normalized_not_summed(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=0.0,
            k_neighbors=2,
            mature_weight=1.0,
            theta=0.01,
            binary_features=True,
        )
        stage1.train([0.0], [1, 0], partition)
        stage1.train([10.0], [0, 1], partition)
        np.testing.assert_allclose(
            stage1.predict_scores([5.0], partition), [0.5, 0.5]
        )

    def test_scores_use_decayed_cluster_weight_and_maturity(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=1.0,
            k_neighbors=1,
            mature_weight=1.5,
            theta=1.0,
            binary_features=True,
        )
        stage1.train([0.0], [1, 0], partition)
        stage1.train([0.0], [0, 1], partition)
        cluster = stage1.micro_clusters[0]
        self.assertAlmostEqual(cluster.weight, 1.5)
        np.testing.assert_allclose(cluster.p_meta, [1.0 / 3.0, 2.0 / 3.0])
        np.testing.assert_allclose(
            stage1.predict_scores_transformed([0.0], partition, timestamp=2),
            [1.0 / 3.0, 2.0 / 3.0],
        )
        before = pickle.dumps(stage1)
        np.testing.assert_array_equal(
            stage1.predict_scores_transformed([0.0], partition, timestamp=3),
            [0.0, 0.0],
        )
        self.assertEqual(before, pickle.dumps(stage1))

    def test_normalized_scores_respect_unequal_neighbor_weights(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=0.0,
            k_neighbors=2,
            mature_weight=1.0,
            theta=0.01,
            binary_features=True,
        )
        for _ in range(3):
            stage1.train([0.0], [1, 0], partition)
        stage1.train([10.0], [0, 1], partition)
        np.testing.assert_allclose(
            stage1.predict_scores([5.0], partition), [0.75, 0.25]
        )

    def test_partition_remap_uses_clipped_sum_of_label_marginals(self):
        old = ((0,), (1,), (2,))
        new = ((0, 1), (2,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=3,
            partition=old,
            decay_rate=0.0,
            k_neighbors=1,
            mature_weight=1.0,
            theta=10.0,
            binary_features=True,
        )
        stage1.train([0.0], [1, 1, 0], old)
        stage1.train([0.0], [1, 0, 1], old)
        stage1.on_partition_change(old, new, moved_labels=(1,))
        cluster = stage1.micro_clusters[0]
        # Label marginals are [1, .5, .5]; union approximation clips 1.5.
        np.testing.assert_allclose(cluster.p_meta, [1.0, 0.5])

    def test_update_tries_mature_cluster_before_closer_immature_cluster(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=0.0,
            k_neighbors=1,
            mature_weight=2.0,
            theta=4.8,
            binary_features=True,
        )
        stage1.train([10.0], [0, 1], partition)  # immature cluster A
        stage1.train([0.0], [1, 0], partition)   # A rejects: cluster B
        stage1.train([0.0], [1, 0], partition)   # B becomes mature
        stage1.train([9.9], [0, 1], partition)   # mature B is tried first

        by_identifier = {
            cluster.identifier: cluster for cluster in stage1.micro_clusters
        }
        self.assertEqual(by_identifier[0].weight, 1.0)
        self.assertEqual(by_identifier[1].weight, 3.0)

    def test_radius_is_maximum_feature_standard_deviation(self):
        partition = ((0,), (1,))
        stage1 = Stage1MicroClusterPredictor(
            n_labels=2,
            partition=partition,
            decay_rate=0.0,
            mature_weight=1.0,
            theta=1.0,
            binary_features=True,
        )
        stage1.train([0.0, 0.0], [1, 0], partition)
        stage1.train([1.0, 1.0], [1, 0], partition)
        self.assertAlmostEqual(stage1.micro_clusters[0].radius, 0.5)

    def test_single_cluster_is_always_active(self):
        stage1 = Stage1MicroClusterPredictor(
            n_labels=3, partition=((0, 1, 2),), binary_features=True
        )
        np.testing.assert_array_equal(
            stage1.predict_scores([999.0], ((0, 1, 2),)), [1.0]
        )


class GateTests(unittest.TestCase):
    def test_gate_unions_threshold_with_deterministic_top_r(self):
        tracker = GateWidthTracker(
            threshold=0.5, r_margin=0, initial_cardinality=2
        )
        selection = tracker.select([0.2, 0.9, 0.2, 0.7])
        self.assertEqual(selection.threshold_clusters, (1, 3))
        self.assertEqual(selection.top_r_clusters, (1, 3))
        self.assertEqual(selection.gated_clusters, (1, 3))

        # Stable label/cluster order breaks equal-score ties.
        tied = tracker.select([0.2, 0.2, 0.2, 0.2])
        self.assertEqual(tied.top_r_clusters, (0, 1))

    def test_cardinality_history_remaps_as_a_bounded_fraction(self):
        tracker = GateWidthTracker(r_margin=0)
        for timestamp in range(1, 101):
            tracker.update(5, 5, timestamp)
        tracker.on_partition_change(2)
        diagnostic = tracker.diagnostics(2)
        self.assertEqual(diagnostic["meta_cardinality_mean"], 2.0)
        self.assertLessEqual(diagnostic["r"], 2)


class ClusterActivationTests(unittest.TestCase):
    def test_every_activator_learns_the_binary_meta_target(self):
        partition = ((0, 1), (2,))
        activation = OnlineClusterActivation(
            n_labels=3,
            partition=partition,
            n_features=1,
            learning_rate=0.1,
            preprocessing="sparse_rms",
        )

        before = pickle.dumps(activation)
        np.testing.assert_array_equal(
            activation.predict_scores([1.0], partition), [0.5, 0.5]
        )
        self.assertEqual(before, pickle.dumps(activation))

        update = activation.train([1.0], [1, 0, 0], partition)
        self.assertEqual(update["active_clusters"], (0,))
        np.testing.assert_array_equal(update["targets"], [1, 0])
        self.assertEqual(update["updated_clusters"], (0, 1))
        self.assertEqual(update["model_update_count"], 2)
        self.assertEqual(
            [model.n_updates for model in activation.models], [1, 1]
        )
        self.assertEqual(
            [model.positive_updates for model in activation.models], [1, 0]
        )
        self.assertEqual(
            [model.negative_updates for model in activation.models], [0, 1]
        )
        self.assertEqual(activation.feature_scaler.n_updates, 1)

        scores = activation.predict_scores([1.0], partition)
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[1], 0.5)
        diagnostic = activation.diagnostics()
        self.assertEqual(
            diagnostic["kind"], "online_logistic_cluster_activation"
        )
        np.testing.assert_array_equal(
            diagnostic["per_cluster_update_counts"], [1, 1]
        )

    def test_exact_cluster_models_survive_partition_migration(self):
        old = ((0, 1), (2, 3))
        new = ((0,), (1,), (2, 3))
        activation = OnlineClusterActivation(
            n_labels=4,
            partition=old,
            n_features=1,
            learning_rate=0.1,
            preprocessing="sparse_rms",
        )
        activation.train([1.0], [0, 0, 1, 0], old)
        old_models = {
            cluster: model
            for cluster, model in zip(old, activation.models)
        }
        scaler_before = pickle.dumps(activation.feature_scaler)

        migration = activation.on_partition_change(old, new)

        self.assertEqual(migration["carried_clusters"], (2,))
        self.assertEqual(migration["reset_clusters"], (0, 1))
        self.assertIs(activation.models[2], old_models[(2, 3)])
        self.assertNotIn(old_models[(0, 1)], activation.models)
        self.assertEqual(
            [activation.models[index].n_updates for index in (0, 1)],
            [0, 0],
        )
        np.testing.assert_array_equal(
            activation.predict_scores([1.0], new)[:2], [0.5, 0.5]
        )
        self.assertEqual(scaler_before, pickle.dumps(activation.feature_scaler))
        self.assertEqual(activation.n_training_samples, 1)
        diagnostic = activation.diagnostics()
        self.assertEqual(diagnostic["partition_changes"], 1)
        self.assertEqual(diagnostic["carried_model_count"], 1)
        self.assertEqual(diagnostic["reset_model_count"], 2)

    def test_single_cluster_is_the_exact_flat_activation_anchor(self):
        partition = ((0, 1, 2),)
        activation = OnlineClusterActivation(
            n_labels=3,
            partition=partition,
            n_features=1,
            preprocessing="none",
        )
        np.testing.assert_array_equal(
            activation.predict_scores([999.0], partition), [1.0]
        )
        activation.train([1.0], [0, 0, 0], partition)
        np.testing.assert_array_equal(
            activation.predict_scores([-999.0], partition), [1.0]
        )
        self.assertEqual(activation.models[0].negative_updates, 1)


class Stage2Tests(unittest.TestCase):
    def test_rms_preprocessing_is_independent_and_sparse_safe(self):
        stage2 = OnlineBinaryRelevance(
            n_labels=2, n_features=2, preprocessing="sparse_rms",
            scaler_decay=0.0, scaler_clip=10.0,
        )
        stage2.train([100.0, 0.0], [1, 0], ((0, 1),))
        self.assertEqual(stage2.feature_scaler.n_updates, 1)
        np.testing.assert_array_equal(
            stage2.transform_features([0.0, 0.0]), [0.0, 0.0]
        )
        np.testing.assert_allclose(
            stage2.transform_features([100.0, 0.0]), [1.0, 0.0]
        )
        diagnostic = stage2.diagnostics()
        self.assertEqual(diagnostic["preprocessing"], "sparse_rms")
        self.assertEqual(diagnostic["feature_scaler"]["kind"], "sparse_rms")
        self.assertEqual(diagnostic["feature_scaler"]["decay_rate"], 0.0)

    def test_rms_scaler_updates_once_per_row_and_survives_label_reset(self):
        class RecordingLearner:
            def __init__(self):
                self.rows = []
                self.n_updates = 0
                self.positive_updates = 0

            def predict_proba(self, _x):
                return 0.5

            def partial_fit(self, x, target):
                self.rows.append(np.asarray(x).copy())
                self.n_updates += 1
                self.positive_updates += int(target)
                return self

        stage2 = OnlineBinaryRelevance(
            n_labels=3, n_features=2,
            model_factory=lambda _label: RecordingLearner(),
            preprocessing="sparse_rms",
        )
        partition = ((0, 1, 2),)
        stage2.train([4.0, 0.0], [1, 0, 1], partition)
        stage2.train([4.0, 0.0], [0, 1, 0], partition)
        self.assertEqual(stage2.feature_scaler.n_updates, 2)
        for learner in stage2.models:
            self.assertEqual(learner.n_updates, 2)
            np.testing.assert_array_equal(learner.rows[1], [1.0, 0.0])

        scaler_before = pickle.dumps(stage2.feature_scaler)
        stage2.reset_labels([1])
        self.assertEqual(scaler_before, pickle.dumps(stage2.feature_scaler))
        self.assertEqual(stage2.models[1].n_updates, 0)

    def test_partition_labels_must_be_exact_integers(self):
        with self.assertRaises(ValueError):
            normalize_partition([[0.9], [1]], 2)

    def test_failing_migration_hook_is_observable_but_not_state_corrupting(self):
        def fail(_label, _model):
            raise RuntimeError("hook failed")

        old = ((0, 1), (2,))
        new = ((0,), (1, 2))
        stage2 = OnlineBinaryRelevance(3, n_features=1, drift_response=fail)
        moved = stage2.on_partition_change(old, new)
        self.assertEqual(moved, (0, 1, 2))
        self.assertEqual(len(stage2.diagnostics()["migration_hook_errors"]), 3)

    def test_index_iterable_is_strict_without_breaking_all_label_indices(self):
        np.testing.assert_array_equal(
            positive_label_mask([0, 1, 2], 3), [True, True, True]
        )
        with self.assertRaises(ValueError):
            positive_label_mask([0.2, 0, 0], 3)

    def test_conditional_training_updates_only_active_cluster(self):
        partition = ((0, 1), (2,))
        stage2 = OnlineBinaryRelevance(
            n_labels=3, n_features=1, learning_rate=0.1
        )
        update = stage2.train([1.0], [1, 0, 0], partition)
        self.assertEqual(update["active_clusters"], (0,))
        self.assertEqual(update["updated_labels"], (0, 1))
        self.assertEqual(stage2.models[0].positive_updates, 1)
        self.assertEqual(stage2.models[1].negative_updates, 1)
        self.assertEqual(stage2.models[2].n_updates, 0)

        self.assertGreater(stage2.predict_proba([1.0])[0], 0.5)
        self.assertLess(stage2.predict_proba([1.0])[1], 0.5)
        self.assertEqual(stage2.predict_proba([1.0])[2], 0.5)

    def test_unconditional_training_updates_every_label_for_every_row(self):
        partition = ((0, 1), (2,))
        stage2 = OnlineBinaryRelevance(
            n_labels=3,
            n_features=1,
            learning_rate=0.1,
            conditional_training=False,
        )
        positive = stage2.train([1.0], [1, 0, 0], partition)
        empty = stage2.train([0.0], [0, 0, 0], partition)

        self.assertEqual(positive["active_clusters"], (0,))
        self.assertEqual(positive["updated_labels"], (0, 1, 2))
        self.assertEqual(empty["active_clusters"], ())
        self.assertEqual(empty["updated_labels"], (0, 1, 2))
        self.assertEqual([model.n_updates for model in stage2.models], [2, 2, 2])
        self.assertEqual(
            [model.negative_updates for model in stage2.models],
            [1, 2, 2],
        )
        self.assertFalse(stage2.diagnostics()["conditional_training"])

    def test_models_survive_partition_migration(self):
        old = ((0, 1), (2,))
        new = ((0,), (1, 2))
        stage2 = OnlineBinaryRelevance(n_labels=3, n_features=1)
        stage2.train([1.0], [1, 0, 0], old)
        identities = tuple(id(model) for model in stage2.models)
        weights = [None if model.weights is None else model.weights.copy()
                   for model in stage2.models]
        moved = stage2.on_partition_change(old, new)
        self.assertEqual(moved, (0, 1, 2))
        self.assertEqual(identities, tuple(id(model) for model in stage2.models))
        for expected, model in zip(weights, stage2.models):
            if expected is not None:
                np.testing.assert_array_equal(expected, model.weights)
        np.testing.assert_array_equal(stage2.migration_counts, [1, 1, 1])
        self.assertTrue(all(
            model.drift_updates_remaining > 0 for model in stage2.models
        ))

    def test_score_combination_respects_gate_and_gamma(self):
        partition = ((0, 1), (2,))
        combined = combine_two_stage_scores(
            [0.25, 0.8], [0.8, 0.4, 0.9], partition,
            gated_clusters=(0,), gamma=0.5,
        )
        np.testing.assert_allclose(combined, [0.4, 0.2, 0.0])
        ignored_stage1 = combine_two_stage_scores(
            [0.0, 0.8], [0.8, 0.4, 0.9], partition,
            gated_clusters=(0,), gamma=0.0,
        )
        np.testing.assert_allclose(ignored_stage1, [0.8, 0.4, 0.0])


class OrchestratorTests(unittest.TestCase):
    def _model(self, partition):
        return TwoStageLabelClusterModel(
            n_labels=3,
            partition=partition,
            n_features=1,
            gate_threshold=0.5,
            r_margin=0,
            gate_decay=0.0,
            activation_kwargs={
                "learning_rate": 0.1,
                "preprocessing": "none",
            },
            stage2_kwargs={
                "learning_rate": 0.1,
                "preprocessing": "none",
            },
        )

    def test_prediction_and_batch_scoring_do_not_mutate_state(self):
        partition = ((0, 1), (2,))
        model = self._model(partition)
        model.train([0.0], [1, 0, 0], partition)
        before = pickle.dumps(model)
        single = model.predict_scores([0.0], partition)
        batch = model.score_current_state_batch([[0.0], [0.0]], partition)
        after = pickle.dumps(model)
        self.assertEqual(before, after)
        np.testing.assert_allclose(batch[0], single)
        np.testing.assert_allclose(batch[1], single)

    def test_score_activates_clusters_and_calibrates_conditional_br(self):
        partition = ((0, 1), (2,))
        model = self._model(partition)
        model.train([1.0], [1, 0, 0], partition)

        result = model.score([1.0], partition)
        activation_scores = model.activation.predict_scores([1.0], partition)
        direct = model.stage2.predict_proba([1.0])

        self.assertGreater(activation_scores[0], 0.5)
        self.assertLess(activation_scores[1], 0.5)
        self.assertEqual(result.gate.gated_clusters, (0,))
        self.assertEqual(result.gate.threshold_clusters, (0,))
        self.assertEqual(result.gate.top_r_clusters, (0,))
        np.testing.assert_allclose(
            result.label_probabilities, [direct[0], direct[1], 0.0]
        )
        np.testing.assert_allclose(
            result.combined_scores,
            [
                activation_scores[0] * direct[0],
                activation_scores[0] * direct[1],
                0.0,
            ],
        )
        self.assertIs(model.stage1, model.activation)
        self.assertTrue(hasattr(model, "gate_tracker"))
        self.assertTrue(model.stage2.conditional_training)
        self.assertFalse(model.diagnostics()["feature_microclusters_enabled"])

    def test_model_rejects_injected_unconditional_stage2(self):
        stage2 = OnlineBinaryRelevance(
            2, n_features=1, conditional_training=False
        )
        with self.assertRaisesRegex(ValueError, "conditional training"):
            TwoStageLabelClusterModel(
                2, partition=((0,), (1,)), n_features=1, stage2=stage2
            )

    def test_default_stage2_is_conditional_and_uses_raw_input(self):
        model = TwoStageLabelClusterModel(
            2, partition=((0, 1),), n_features=1,
            stage2_kwargs={"preprocessing": "sparse_rms"},
        )
        self.assertEqual(model.stage2_input_source, "raw")
        self.assertTrue(model.stage2.conditional_training)

    def test_partition_change_migrates_activators_and_stage2_models(self):
        old = ((0, 1), (2,))
        new = ((0,), (1, 2))
        model = self._model(old)
        model.train([0.0], [1, 0, 0], old)
        identities = tuple(id(item) for item in model.stage2.models)
        moved = model.on_partition_change(old, new, moved_labels=(1, 2))
        self.assertEqual(moved, (1, 2))
        self.assertEqual(model.partition, new)
        self.assertEqual(identities, tuple(id(item) for item in model.stage2.models))
        self.assertEqual(model.activation.partition, new)
        self.assertEqual(
            model.last_activation_partition_change["carried_clusters"], ()
        )
        self.assertEqual(
            model.last_activation_partition_change["reset_clusters"], (0, 1)
        )
        self.assertIs(model.stage1, model.activation)
        self.assertTrue(hasattr(model, "gate_tracker"))
        np.testing.assert_array_equal(model.stage2.migration_counts, [0, 1, 1])

    def test_invalid_partition_migration_is_atomic(self):
        old = ((0, 1), (2,))
        new = ((0,), (1, 2))
        model = self._model(old)
        model.train([1.0], [1, 0, 0], old)
        before = pickle.dumps(model)

        with self.assertRaises(ValueError):
            model.on_partition_change(
                old, new, moved_labels=(99,)
            )

        self.assertEqual(before, pickle.dumps(model))
        self.assertEqual(model.partition, old)
        self.assertEqual(model.activation.partition, old)

    def test_error_diagnostics_split_activation_and_br_misses(self):
        partition = ((0,), (1,), (2,))
        model = self._model(partition)
        gate = GateSelection(
            gated_clusters=(0, 2),
            threshold_clusters=(0, 2),
            top_r_clusters=(0,),
            r=1,
            threshold=0.5,
            cardinality_mean=1.0,
            cardinality_bound=0.0,
            effective_sample_size=1.0,
        )
        result = TwoStagePrediction(
            stage1_scores=np.asarray([0.9, 0.1, 0.8]),
            gate=gate,
            label_probabilities=np.asarray([0.4, 0.0, 0.6]),
            combined_scores=np.asarray([0.36, 0.0, 0.48]),
        )
        diagnostic = model.error_diagnostics(
            [1, 1, 0], partition, result, prediction=[0, 0, 0]
        )
        self.assertEqual(diagnostic["activation_missed_clusters"], (1,))
        self.assertEqual(diagnostic["activation_missed_labels"], (1,))
        self.assertEqual(diagnostic["br_missed_labels"], (0,))
        self.assertEqual(
            diagnostic["false_positive_activated_clusters"], (2,)
        )
        self.assertEqual(diagnostic["false_negative_labels"], (0, 1))
        self.assertEqual(diagnostic["scored_labels"], (0, 2))
        self.assertEqual(diagnostic["label_miss_rate"], 1.0)
        self.assertEqual(diagnostic["activation_cluster_miss_rate"], 0.5)
        self.assertEqual(diagnostic["activation_label_miss_rate"], 0.5)
        self.assertEqual(diagnostic["br_label_miss_rate"], 0.5)

    def test_single_cluster_matches_flat_stage2_scores(self):
        partition = ((0, 1, 2),)
        model = self._model(partition)
        examples = [
            ([0.0], [1, 0, 0]),
            ([1.0], [0, 1, 1]),
            ([1.0], [0, 1, 0]),
        ]
        for x, y in examples:
            model.train(x, y, partition)
        flat_probabilities = model.stage2.predict_proba([1.0])
        np.testing.assert_array_equal(
            model.predict_scores([1.0], partition), flat_probabilities
        )

    def test_train_updates_only_labels_in_true_active_clusters(self):
        partition = ((0, 1), (2,))
        model = self._model(partition)

        first = model.train([1.0], [1, 0, 0], partition)
        second = model.train([0.0], [0, 0, 0], partition)

        self.assertEqual(first["updated_activation_clusters"], (0, 1))
        self.assertEqual(second["updated_activation_clusters"], (0, 1))
        self.assertEqual(first["updated_labels"], (0, 1))
        self.assertEqual(second["updated_labels"], ())
        self.assertEqual(first["model_update_count"], 2)
        self.assertEqual(second["model_update_count"], 0)
        self.assertEqual(first["activation_model_update_count"], 2)
        self.assertEqual(second["activation_model_update_count"], 2)
        self.assertEqual(
            [item.n_updates for item in model.stage2.models], [1, 1, 0]
        )
        self.assertEqual(
            [item.n_updates for item in model.activation.models], [2, 2]
        )

    def test_train_shares_one_shot_targets_between_both_layers(self):
        partition = ((0, 1), (2,))
        model = self._model(partition)

        update = model.train([1.0], (label for label in (0,)), partition)

        self.assertEqual(update["active_clusters"], (0,))
        self.assertEqual(update["updated_labels"], (0, 1))
        self.assertEqual(
            [item.positive_updates for item in model.activation.models],
            [1, 0],
        )
        self.assertEqual(
            [item.positive_updates for item in model.stage2.models],
            [1, 0, 0],
        )


if __name__ == "__main__":
    unittest.main()
