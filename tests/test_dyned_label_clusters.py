import math
import sys
import types
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from dyned_label_clusters import (
    LabelClusterConfig,
    LabelClusterManager,
    LazyDecayedCooccurrence,
    WeightedHoeffdingMean,
    _maximum_overlap_pairs,
)


class WeightedHoeffdingMeanTests(unittest.TestCase):
    def test_decay_mean_effective_size_and_bound(self):
        tracker = WeightedHoeffdingMean(
            decay_rate=1.0,
            confidence=0.05,
            min_effective_samples=10.0,
        )
        tracker.update(1.0, 0)
        tracker.update(0.0, 1)

        self.assertAlmostEqual(tracker.mean, 1.0 / 3.0)
        self.assertAlmostEqual(tracker.weight_sum, 1.5)
        self.assertAlmostEqual(tracker.squared_weight_sum, 1.25)
        self.assertAlmostEqual(tracker.effective_sample_size, 1.8)
        expected = math.sqrt(math.log(20.0) / (2.0 * 1.8))
        self.assertAlmostEqual(tracker.bound, expected)

    def test_frozen_baseline_detects_only_a_bounded_drop(self):
        tracker = WeightedHoeffdingMean(
            decay_rate=0.0,
            confidence=0.5,
            min_effective_samples=2.0,
        )
        tracker.update(1.0, 0)
        self.assertFalse(tracker.armed)
        tracker.update(1.0, 1)
        self.assertTrue(tracker.armed)
        self.assertEqual(tracker.baseline, 1.0)

        for index in range(2, 6):
            tracker.update(0.0, index)
        self.assertTrue(tracker.significant_drop)
        self.assertEqual(tracker.baseline, 1.0)


class CooccurrenceTests(unittest.TestCase):
    def test_shared_lazy_decay_and_cosine_affinity(self):
        tracker = LazyDecayedCooccurrence(n_labels=2, decay_rate=1.0)
        tracker.update({0, 1}, 0)
        tracker.update(set(), 1)

        np.testing.assert_allclose(tracker.marginal_mass, [0.5, 0.5])
        self.assertAlmostEqual(tracker.affinities[0, 1], 1.0)

        tracker.update({0}, 2)
        np.testing.assert_allclose(tracker.marginal_mass, [1.25, 0.25])
        self.assertAlmostEqual(
            tracker.affinities[0, 1], 0.25 / math.sqrt(1.25 * 0.25)
        )


class PartitionManagerTests(unittest.TestCase):
    def test_trigger_watch_is_not_evicted_with_bounded_history(self):
        manager = LabelClusterManager(
            2,
            LabelClusterConfig(
                start_in_warmup=False,
                enable_global_trigger=False,
                enable_cohesion_trigger=False,
                forced_recluster_interval=1,
                trigger_history_size=1,
            ),
        )
        manager.watch_trigger_fires_from(2)
        for sample in (1, 2, 3):
            manager.update([1, 0], sample)
        diagnostics = manager.diagnostics
        self.assertEqual(
            diagnostics["trigger_fire_history"][0]["sample_index"], 3
        )
        self.assertTrue(diagnostics["trigger_fire_history_truncated"])
        self.assertEqual(
            diagnostics["trigger_watch"]["first_fire"]["sample_index"], 2
        )

    @staticmethod
    def config(**overrides):
        values = dict(
            decay_rate=0.0,
            confidence=0.05,
            global_min_effective_samples=2.0,
            cluster_min_effective_samples=2.0,
            max_cluster_size=12,
            cluster_method="greedy_modularity",
        )
        values.update(overrides)
        return LabelClusterConfig(**values)

    def test_warmup_reclusters_and_returns_change_metadata(self):
        manager = LabelClusterManager(4, self.config())
        self.assertIsNone(manager.update({0, 1}, 0))
        event = manager.update({2, 3}, 1)

        self.assertIsNotNone(event)
        self.assertEqual(event.reason, "warmup_complete")
        self.assertEqual(set(event.new_parts), {(0, 1), (2, 3)})
        self.assertEqual(manager.partition, event.new_parts)
        self.assertEqual(event.moved_labels, (2, 3))
        self.assertEqual(event.conditioning_changed_labels, (0, 1, 2, 3))
        self.assertFalse(manager.diagnostics["warmup"])
        self.assertFalse(manager.diagnostics["global_trigger"]["armed"])

    def test_auto_partitioning_uses_louvain_with_configured_parameters(self):
        calls = {}

        class FakeGraph:
            def __init__(self):
                self.nodes = []
                self.edges = []

            def add_nodes_from(self, nodes):
                self.nodes.extend(nodes)

            def add_edge(self, left, right, weight):
                self.edges.append((left, right, weight))

        def fake_louvain(graph, weight, resolution, seed):
            calls.update({
                "graph": graph,
                "weight": weight,
                "resolution": resolution,
                "seed": seed,
            })
            return ({0, 1}, {2, 3})

        fake_networkx = types.SimpleNamespace(
            Graph=FakeGraph,
            community=types.SimpleNamespace(
                louvain_communities=fake_louvain
            ),
        )
        manager = LabelClusterManager(
            4,
            self.config(
                cluster_method="auto",
                resolution=1.7,
                louvain_seed=23,
                start_in_warmup=False,
            ),
        )
        manager.cooccurrence.update({0, 1}, 0)
        manager.cooccurrence.update({2, 3}, 1)

        with patch.dict(sys.modules, {"networkx": fake_networkx}):
            parts, backend = manager._cluster_members(range(4))

        self.assertEqual(parts, [(0, 1), (2, 3)])
        self.assertEqual(backend, "networkx_louvain")
        self.assertEqual(calls["weight"], "weight")
        self.assertEqual(calls["resolution"], 1.7)
        self.assertEqual(calls["seed"], 23)
        self.assertEqual(calls["graph"].nodes, [0, 1, 2, 3])

    def test_cohesion_drop_splits_only_the_affected_cluster(self):
        manager = LabelClusterManager(
            4,
            self.config(confidence=0.5, start_in_warmup=False),
            initial_partition=[[0, 1, 2, 3]],
        )
        samples = [{0, 1}, {2, 3}] + [{0}] * 12
        event = None
        for sample_index, labels in enumerate(samples):
            event = manager.update(labels, sample_index)
            if event is not None:
                break

        self.assertIsNotNone(event)
        self.assertEqual(event.reason, "cohesion_split")
        self.assertEqual(set(event.new_parts), {(0, 1), (2, 3)})
        self.assertEqual(manager.diagnostics["trigger_fire_counts"]["cohesion"], 1)
        self.assertEqual(
            manager.diagnostics["trigger_fire_history"][-1]["reason"],
            "cohesion",
        )

    def test_global_fitness_drop_can_merge_clusters(self):
        manager = LabelClusterManager(
            4,
            self.config(
                global_min_effective_samples=4.0,
                cluster_min_effective_samples=1000.0,
                start_in_warmup=False,
            ),
            initial_partition=[[0, 1], [2, 3]],
        )
        samples = (
            [{0, 1}, {2, 3}, {0, 1}, {2, 3}]
            + [{0, 2}] * 40
        )
        event = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sample_index, labels in enumerate(samples):
                event = manager.update(labels, sample_index)
                if event is not None:
                    break

        self.assertIsNotNone(event)
        self.assertEqual(event.reason, "global_fitness_drop")
        self.assertNotEqual(set(event.old_parts), set(event.new_parts))
        self.assertEqual(
            manager.diagnostics["trigger_fire_counts"]["global_fitness"], 1
        )
        self.assertEqual(
            manager.diagnostics["trigger_fire_history"][-1]["reason"],
            "global_fitness",
        )

    def test_random_matched_ablation_preserves_detected_cluster_sizes(self):
        manager = LabelClusterManager(
            4,
            self.config(
                global_min_effective_samples=4.0,
                cluster_method="random_matched",
            ),
        )
        event = None
        for index, labels in enumerate(({0, 1}, {2, 3}) * 3):
            event = manager.update(labels, index)
            if event is not None:
                break
        self.assertIsNotNone(event)
        self.assertEqual(sorted(map(len, event.new_parts)), [2, 2])
        self.assertIn("random_matched", event.clustering_backend)

    def test_balance_repair_enforces_maximum_cluster_size(self):
        manager = LabelClusterManager(
            7,
            self.config(max_cluster_size=3, start_in_warmup=False),
            initial_partition=[range(7)],
        )
        manager.update(set(range(7)), 0)
        event = manager.force_recluster(reason="test_balance")

        self.assertIsNotNone(event)
        self.assertLessEqual(max(map(len, manager.partition)), 3)
        self.assertEqual(
            set(label for part in manager.partition for label in part),
            set(range(7)),
        )
        self.assertIn("balanced_repair", event.clustering_backend)

    def test_drift_reset_discards_affinities_but_keeps_lifetime_history(self):
        manager = LabelClusterManager(
            4,
            self.config(
                global_min_effective_samples=2.0,
                cluster_method="greedy_modularity",
            ),
        )
        manager.watch_trigger_fires_from(2)
        manager.update([1, 1, 0, 0], 1)
        event = manager.update([1, 1, 0, 0], 2)
        self.assertIsNotNone(event)
        self.assertGreater(manager.cooccurrence.marginal_mass.sum(), 0.0)
        event_counts = dict(manager.diagnostics["event_counts"])
        watch_start = manager.diagnostics["trigger_watch"]["start_sample"]

        manager.reset_for_drift()

        self.assertEqual(manager.partition, ((0, 1, 2, 3),))
        np.testing.assert_array_equal(
            manager.cooccurrence.marginal_mass, np.zeros(4)
        )
        np.testing.assert_array_equal(
            manager.cooccurrence.affinities, np.zeros((4, 4))
        )
        self.assertEqual(manager.diagnostics["event_counts"], event_counts)
        self.assertEqual(
            manager.diagnostics["trigger_watch"]["start_sample"],
            watch_start,
        )
        self.assertTrue(manager.diagnostics["warmup"])
        self.assertEqual(manager.diagnostics["nursery_labels"], (0, 1, 2, 3))
        manager.update([0, 0, 1, 1], 10)

    def test_retrain_from_window_builds_one_final_partition(self):
        manager = LabelClusterManager(
            4,
            self.config(
                global_min_effective_samples=1000.0,
                enable_global_trigger=False,
                enable_cohesion_trigger=False,
            ),
        )
        observations = [
            ([1, 0, 1, 0], sample_index)
            if sample_index % 2 == 0
            else ([0, 1, 0, 1], sample_index)
            for sample_index in range(10, 18)
        ]

        event = manager.retrain_from_window(observations)

        self.assertIsNotNone(event)
        self.assertEqual(event.reason, "adwin_retrain")
        self.assertEqual(manager.partition, ((0, 2), (1, 3)))
        self.assertFalse(manager.diagnostics["warmup"])
        self.assertEqual(manager.diagnostics["trigger_fire_counts"], {})
        self.assertNotIn(
            "adwin_retrain", manager.diagnostics["event_counts"]
        )
        self.assertEqual(manager.diagnostics["nursery_labels"], ())

        flat = LabelClusterManager(
            4,
            self.config(start_in_warmup=False, freeze_after_warmup=True),
        )
        self.assertIsNone(flat.retrain_from_window(observations))
        self.assertEqual(flat.partition, ((0, 1, 2, 3),))

    def test_binary_indicator_and_index_set_inputs(self):
        manager = LabelClusterManager(3, self.config())
        manager.update(np.array([1, 0, 1], dtype=np.int8), 0)
        manager.update({0, 2}, 1)
        np.testing.assert_allclose(manager.cooccurrence.marginal_mass, [2, 0, 2])
        self.assertAlmostEqual(manager.cooccurrence.affinities[0, 2], 1.0)

    def test_index_iterable_input(self):
        manager = LabelClusterManager(3, self.config())
        manager.update([0, 1, 2], 0)
        np.testing.assert_allclose(manager.cooccurrence.marginal_mass, [1, 1, 1])

    def test_disarmed_starvation_is_visible_and_warned_once(self):
        manager = LabelClusterManager(
            3,
            self.config(
                global_min_effective_samples=10.0,
                disarmed_warning_after_samples=2,
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for sample_index in range(6):
                manager.update({0}, sample_index)
        self.assertEqual(len(caught), 1)
        self.assertIn("global partition-fitness", str(caught[0].message))
        self.assertEqual(len(manager.diagnostics["warning_messages"]), 1)

    def test_rejects_non_monotonic_sample_indices(self):
        manager = LabelClusterManager(2, self.config())
        manager.update({0}, 5)
        with self.assertRaises(ValueError):
            manager.update({1}, 5)


class MatchingTests(unittest.TestCase):
    def test_overlap_assignment_is_globally_optimal_not_greedy(self):
        overlap = np.asarray([[9, 8], [8, 0]], dtype=np.int64)
        pairs = set(_maximum_overlap_pairs(overlap))
        self.assertEqual(pairs, {(0, 1), (1, 0)})
        self.assertEqual(sum(overlap[row, col] for row, col in pairs), 16)


if __name__ == "__main__":
    unittest.main()
