"""Streaming label-dependency clustering for the two-stage ML-DynED design.

The module deliberately does not depend on the prediction or ensemble code.  A
caller supplies the revealed labels for each stream item and receives a
``PartitionChangeEvent`` whenever the label partition actually changes.  The
event contains enough information for callers to migrate cluster-level state
and notify per-label learners whose conditioning event changed.

NetworkX provides Louvain clustering. A deterministic greedy-modularity
implementation is available as an explicit clustering method.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


PartitionSnapshot = Tuple[Tuple[int, Tuple[int, ...]], ...]


@dataclass(frozen=True)
class PartitionChangeEvent:
    """Structured description of an applied partition change.

    ``moved_labels`` contains labels whose stable cluster ID changed.
    ``conditioning_changed_labels`` is deliberately broader: it also contains
    labels that retained an ID while their cluster gained or lost peers.  The
    latter is the safest set to pass to a learner drift-response hook.
    """

    sample_index: int
    reason: str
    old_partition: PartitionSnapshot
    new_partition: PartitionSnapshot
    moved_labels: Tuple[int, ...]
    conditioning_changed_labels: Tuple[int, ...]
    preserved_cluster_ids: Tuple[int, ...]
    state_carried_cluster_ids: Tuple[int, ...]
    affected_cluster_ids: Tuple[int, ...]
    clustering_backend: str

    @property
    def old_parts(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(labels for _, labels in self.old_partition)

    @property
    def new_parts(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(labels for _, labels in self.new_partition)


@dataclass(frozen=True)
class LabelClusterConfig:
    """Configuration for :class:`LabelClusterManager`."""

    decay_rate: float = 0.001
    confidence: float = 0.05
    global_min_effective_samples: float = 200.0
    cluster_min_effective_samples: float = 50.0
    max_cluster_size: int = 12
    resolution: float = 1.0
    cluster_method: str = "auto"
    edge_threshold: float = 0.0
    louvain_seed: int = 0
    local_split_fallback: bool = True
    forced_recluster_interval: Optional[int] = None
    disarmed_warning_after_samples: Optional[int] = None
    trigger_history_size: int = 100
    start_in_warmup: bool = True
    enable_global_trigger: bool = True
    enable_cohesion_trigger: bool = True
    freeze_after_warmup: bool = False
    nursery_min_label_mass: Optional[float] = None

class WeightedHoeffdingMean:
    """Exponentially weighted mean with a one-sided Hoeffding trigger.

    Decay is applied only when a contributing observation arrives.  A gap of
    ``d`` stream samples multiplies the value and weight sums by
    ``2**(-decay_rate*d)`` and the squared-weight sum by its square.
    """

    def __init__(
        self,
        decay_rate: float,
        confidence: float,
        min_effective_samples: float,
    ) -> None:
        self.decay_rate = float(decay_rate)
        self.confidence = float(confidence)
        self.min_effective_samples = float(min_effective_samples)
        self.reset()

    def reset(self, sample_index: Optional[int] = None) -> None:
        self.value_sum = 0.0
        self.weight_sum = 0.0
        self.squared_weight_sum = 0.0
        self.last_contribution: Optional[int] = None
        self.baseline: Optional[float] = None
        self.baseline_bound: Optional[float] = None
        self.armed = False
        self.disarmed_since: Optional[int] = sample_index
        self.warning_emitted = False

    def observe_time(self, sample_index: int) -> None:
        if self.disarmed_since is None and not self.armed:
            self.disarmed_since = int(sample_index)

    def update(self, value: float, sample_index: int) -> None:
        value = float(value)
        sample_index = int(sample_index)
        self.observe_time(sample_index)
        if self.last_contribution is not None:
            gap = sample_index - self.last_contribution
            factor = 2.0 ** (-self.decay_rate * gap)
            self.value_sum *= factor
            self.weight_sum *= factor
            self.squared_weight_sum *= factor * factor
        self.value_sum += value
        self.weight_sum += 1.0
        self.squared_weight_sum += 1.0
        self.last_contribution = sample_index

        if not self.armed and self.effective_sample_size >= self.min_effective_samples:
            self.baseline = self.mean
            self.baseline_bound = self.bound
            self.armed = True

    @property
    def mean(self) -> Optional[float]:
        if self.weight_sum <= 0.0:
            return None
        return self.value_sum / self.weight_sum

    @property
    def effective_sample_size(self) -> float:
        if self.squared_weight_sum <= 0.0:
            return 0.0
        return (self.weight_sum * self.weight_sum) / self.squared_weight_sum

    @property
    def bound(self) -> float:
        n_eff = self.effective_sample_size
        if n_eff <= 0.0:
            return math.inf
        return math.sqrt(math.log(1.0 / self.confidence) / (2.0 * n_eff))

    @property
    def significant_drop(self) -> bool:
        current = self.mean
        if (
            not self.armed
            or current is None
            or self.baseline is None
            or self.baseline_bound is None
        ):
            return False
        return self.baseline - current > self.baseline_bound + self.bound

    def diagnostic(self, sample_index: Optional[int]) -> Dict[str, object]:
        elapsed: Optional[int] = None
        if sample_index is not None and self.disarmed_since is not None:
            elapsed = max(0, int(sample_index) - self.disarmed_since)
        return {
            "armed": self.armed,
            "disarmed_samples": elapsed,
        }


class LazyDecayedCooccurrence:
    """Pair and marginal masses sharing one lazily updated decay scale."""

    _RENORMALIZE_AT = 1e-100

    def __init__(self, n_labels: int, decay_rate: float) -> None:
        n_labels = int(n_labels)
        self.n_labels = int(n_labels)
        self.decay_rate = float(decay_rate)
        self._pair_mass = np.zeros((n_labels, n_labels), dtype=np.float64)
        self._marginal_mass = np.zeros(n_labels, dtype=np.float64)
        self._scale = 1.0
        self.last_sample_index: Optional[int] = None

    def _advance(self, sample_index: int) -> None:
        sample_index = int(sample_index)
        if self.last_sample_index is not None:
            gap = sample_index - self.last_sample_index
            if gap <= 0:
                raise ValueError("sample_index must strictly increase.")
            self._scale *= 2.0 ** (-self.decay_rate * gap)
            if self._scale < self._RENORMALIZE_AT:
                self._pair_mass *= self._scale
                self._marginal_mass *= self._scale
                self._scale = 1.0
        self.last_sample_index = sample_index

    def update(self, labels: Iterable[int], sample_index: int) -> None:
        self._advance(sample_index)
        ordered = sorted(set(int(label) for label in labels))
        if not ordered:
            return
        increment = 1.0 / self._scale
        self._marginal_mass[np.asarray(ordered, dtype=np.int64)] += increment
        for offset, left in enumerate(ordered[:-1]):
            for right in ordered[offset + 1 :]:
                self._pair_mass[left, right] += increment
                self._pair_mass[right, left] += increment

    @property
    def marginal_mass(self) -> np.ndarray:
        return self._marginal_mass.copy() * self._scale

    @property
    def affinities(self) -> np.ndarray:
        # The shared scale cancels from C_ij / sqrt(N_i N_j), so the raw
        # scaled representation is both faster and numerically more accurate.
        denominator = np.sqrt(
            self._marginal_mass[:, None] * self._marginal_mass[None, :]
        )
        affinity = np.zeros_like(self._pair_mass)
        np.divide(
            self._pair_mass,
            denominator,
            out=affinity,
            where=denominator > 0.0,
        )
        np.fill_diagonal(affinity, 0.0)
        np.clip(affinity, 0.0, 1.0, out=affinity)
        return affinity


def _linear_sum_assignment(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure NumPy/Python Hungarian assignment for a rectangular cost matrix."""

    matrix = np.asarray(cost, dtype=np.float64)
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    transposed = rows > columns
    if transposed:
        matrix = matrix.T
        rows, columns = matrix.shape

    # The shortest augmenting-path form below requires rows <= columns.
    u = np.zeros(rows + 1, dtype=np.float64)
    v = np.zeros(columns + 1, dtype=np.float64)
    p = np.zeros(columns + 1, dtype=np.int64)
    way = np.zeros(columns + 1, dtype=np.int64)
    tolerance = 1e-15

    for row in range(1, rows + 1):
        p[0] = row
        min_value = np.full(columns + 1, np.inf, dtype=np.float64)
        used = np.zeros(columns + 1, dtype=bool)
        column0 = 0
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                current = matrix[row0 - 1, column - 1] - u[row0] - v[column]
                if current < min_value[column] - tolerance:
                    min_value[column] = current
                    way[column] = column0
                if (
                    min_value[column] < delta - tolerance
                    or (
                        abs(min_value[column] - delta) <= tolerance
                        and (column1 == 0 or column < column1)
                    )
                ):
                    delta = min_value[column]
                    column1 = column
            for column in range(columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    min_value[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    row_for_column = p[1:]
    valid_columns = np.flatnonzero(row_for_column > 0)
    assigned_rows = row_for_column[valid_columns] - 1
    assigned_columns = valid_columns
    order = np.argsort(assigned_rows, kind="stable")
    assigned_rows = assigned_rows[order]
    assigned_columns = assigned_columns[order]
    if transposed:
        return assigned_columns.astype(np.int64), assigned_rows.astype(np.int64)
    return assigned_rows.astype(np.int64), assigned_columns.astype(np.int64)


def _maximum_overlap_pairs(overlap: np.ndarray) -> List[Tuple[int, int]]:
    overlap = np.asarray(overlap, dtype=np.int64)
    if overlap.size == 0:
        return []
    rows, columns = _linear_sum_assignment(-overlap.astype(np.float64))
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if overlap[row, column] > 0
    ]


def _greedy_modularity_communities(
    affinity: np.ndarray, resolution: float
) -> List[Tuple[int, ...]]:
    """Deterministic Clauset-Newman-Moore-style weighted communities."""

    matrix = np.asarray(affinity, dtype=np.float64)
    n_labels = matrix.shape[0]
    if n_labels == 0:
        return []
    total_edge_weight = float(np.triu(matrix, 1).sum())
    if total_edge_weight <= 0.0:
        return [(index,) for index in range(n_labels)]
    degrees = matrix.sum(axis=1)
    communities: List[Tuple[int, ...]] = [(index,) for index in range(n_labels)]
    tolerance = 1e-12

    while len(communities) > 1:
        best_gain = tolerance
        best_pair: Optional[Tuple[int, int]] = None
        for left_index in range(len(communities) - 1):
            left = communities[left_index]
            left_degree = float(degrees[np.asarray(left, dtype=np.int64)].sum())
            for right_index in range(left_index + 1, len(communities)):
                right = communities[right_index]
                right_degree = float(
                    degrees[np.asarray(right, dtype=np.int64)].sum()
                )
                between = float(
                    matrix[np.ix_(
                        np.asarray(left, dtype=np.int64),
                        np.asarray(right, dtype=np.int64),
                    )].sum()
                )
                gain = (
                    between / total_edge_weight
                    - resolution
                    * left_degree
                    * right_degree
                    / (2.0 * total_edge_weight * total_edge_weight)
                )
                if gain > best_gain + tolerance:
                    best_gain = gain
                    best_pair = (left_index, right_index)
        if best_pair is None:
            break
        left_index, right_index = best_pair
        merged = tuple(
            sorted(communities[left_index] + communities[right_index])
        )
        communities = [
            community
            for index, community in enumerate(communities)
            if index not in {left_index, right_index}
        ]
        communities.append(merged)
        communities.sort(key=lambda labels: (labels[0], len(labels), labels))
    return communities


def _balanced_kmeans_parts(
    affinity: np.ndarray,
    members: Sequence[int],
    n_parts: int,
    max_iterations: int = 30,
) -> List[Tuple[int, ...]]:
    """Split affinity rows into deterministic, near-equal-size parts."""

    labels = tuple(sorted(int(member) for member in members))
    n_items = len(labels)
    if n_parts <= 1 or n_items <= 1:
        return [labels]
    n_parts = min(int(n_parts), n_items)
    local = np.asarray(affinity, dtype=np.float64)[np.ix_(labels, labels)]

    # Deterministic farthest-first centroids.
    first = int(np.argmax(np.einsum("ij,ij->i", local, local)))
    selected = [first]
    while len(selected) < n_parts:
        distances = np.full(n_items, np.inf, dtype=np.float64)
        for centroid_index in selected:
            difference = local - local[centroid_index]
            distances = np.minimum(
                distances, np.einsum("ij,ij->i", difference, difference)
            )
        distances[np.asarray(selected, dtype=np.int64)] = -1.0
        selected.append(int(np.argmax(distances)))
    centroids = local[np.asarray(selected, dtype=np.int64)].copy()

    base_size, remainder = divmod(n_items, n_parts)
    capacities = [base_size + (1 if index < remainder else 0) for index in range(n_parts)]
    slot_to_part = np.asarray(
        [part for part, size in enumerate(capacities) for _ in range(size)],
        dtype=np.int64,
    )
    previous_assignment: Optional[np.ndarray] = None

    for _ in range(max_iterations):
        difference = local[:, None, :] - centroids[None, :, :]
        squared_distance = np.einsum("ijk,ijk->ij", difference, difference)
        slot_cost = squared_distance[:, slot_to_part]
        item_rows, slots = _linear_sum_assignment(slot_cost)
        assignment = np.empty(n_items, dtype=np.int64)
        assignment[item_rows] = slot_to_part[slots]
        if previous_assignment is not None and np.array_equal(
            assignment, previous_assignment
        ):
            break
        previous_assignment = assignment.copy()
        for part in range(n_parts):
            centroids[part] = local[assignment == part].mean(axis=0)

    result = [
        tuple(labels[index] for index in np.flatnonzero(assignment == part))
        for part in range(n_parts)
    ]
    return sorted(result, key=lambda part: (part[0], len(part), part))


class LabelClusterManager:
    """Own the streaming label partition and its statistically bounded triggers.

    Parameters
    ----------
    n_labels:
        Fixed label universe, addressed by zero-based integer indices.
    config:
        Optional :class:`LabelClusterConfig`.
    initial_partition:
        Optional iterable of label-index iterables.  Supplying one bypasses the
        flat warm-up partition and is useful when restoring prior state.
    """

    def __init__(
        self,
        n_labels: int,
        config: Optional[LabelClusterConfig] = None,
        initial_partition: Optional[Iterable[Iterable[int]]] = None,
    ) -> None:
        self.n_labels = int(n_labels)
        self.config = config if config is not None else LabelClusterConfig()
        self.cooccurrence = LazyDecayedCooccurrence(
            n_labels=self.n_labels, decay_rate=self.config.decay_rate
        )
        self._global = self._new_trigger(
            self.config.global_min_effective_samples
        )
        self._warning_messages: List[str] = []
        self._event_counts: Dict[str, int] = {}
        self._trigger_fire_counts: Dict[str, int] = {}
        self._trigger_fire_history = deque(
            maxlen=self.config.trigger_history_size
        )
        self._trigger_watch_start: Optional[int] = None
        self._first_watched_trigger_fire: Optional[Dict[str, object]] = None
        self._noop_recluster_counts: Dict[str, int] = {}
        self._last_sample_index: Optional[int] = None
        self._first_sample_index: Optional[int] = None
        self._last_full_recluster: Optional[int] = None
        self._next_cluster_id = 0

        if initial_partition is None:
            parts = [tuple(range(self.n_labels))]
            self._warmup = bool(self.config.start_in_warmup)
            self._nursery_labels = (
                set(range(self.n_labels)) if self._warmup else set()
            )
        else:
            parts = self._normalize_parts(initial_partition)
            self._warmup = False
            self._nursery_labels = set()
        self._nursery_ready: Set[int] = set()
        self._nursery_min_mass = float(
            self.config.cluster_min_effective_samples
            if self.config.nursery_min_label_mass is None
            else self.config.nursery_min_label_mass
        )
        self._clusters: Dict[int, Tuple[int, ...]] = {}
        for part in parts:
            cluster_id = self._allocate_cluster_id()
            self._clusters[cluster_id] = part
        self._label_to_cluster = self._build_label_map(self._clusters)
        self._cohesion: Dict[int, WeightedHoeffdingMean] = {
            cluster_id: self._new_trigger(
                self.config.cluster_min_effective_samples
            )
            for cluster_id, labels in self._clusters.items()
            if len(labels) >= 2
        }
        self._warn_if_floor_is_unreachable()

    def _new_trigger(self, minimum: float) -> WeightedHoeffdingMean:
        return WeightedHoeffdingMean(
            decay_rate=self.config.decay_rate,
            confidence=self.config.confidence,
            min_effective_samples=minimum,
        )

    def _allocate_cluster_id(self) -> int:
        cluster_id = self._next_cluster_id
        self._next_cluster_id += 1
        return cluster_id

    def reset_for_drift(self) -> None:
        """Discard learned affinities while preserving lifetime diagnostics.

        Explicit full structural retraining may replay only examples retained
        by an external adaptive window. Such a replay must not mix those
        examples with label co-occurrences or trigger baselines from the
        discarded concept. This standalone utility therefore restores the
        manager's learning state to the same flat starting point used at
        construction, while keeping lifetime diagnostics and monotonically
        increasing cluster IDs intact. Normal ADWIN predictor responses do
        not call this method.
        """

        self.cooccurrence = LazyDecayedCooccurrence(
            n_labels=self.n_labels, decay_rate=self.config.decay_rate
        )
        self._global = self._new_trigger(
            self.config.global_min_effective_samples
        )
        self._last_sample_index = None
        self._first_sample_index = None
        self._last_full_recluster = None

        self._warmup = bool(self.config.start_in_warmup)
        self._nursery_labels = (
            set(range(self.n_labels)) if self._warmup else set()
        )
        self._nursery_ready = set()

        cluster_id = self._allocate_cluster_id()
        flat = tuple(range(self.n_labels))
        self._clusters = {cluster_id: flat}
        self._label_to_cluster = self._build_label_map(self._clusters)
        self._cohesion = {}
        if len(flat) >= 2:
            self._cohesion[cluster_id] = self._new_trigger(
                self.config.cluster_min_effective_samples
            )

    def retrain_from_window(
        self, observations: Iterable[Tuple[Iterable[int], int]]
    ) -> Optional[PartitionChangeEvent]:
        """Rebuild label affinities and one final partition from a window.

        The retained observations are ingested without running online drift
        triggers on replayed history.  This avoids counting internal replay
        transitions as fresh structural alarms.  Adaptive and frozen modes
        finish with one clustering pass; flat mode intentionally keeps its
        single-cluster ablation invariant.
        """

        self.reset_for_drift()
        last_sample_index: Optional[int] = None
        for y, sample_index in observations:
            sample_index = int(sample_index)
            if (
                last_sample_index is not None
                and sample_index <= last_sample_index
            ):
                raise ValueError(
                    "window sample indices must strictly increase"
                )
            labels = self._normalize_labels(y)
            if self._first_sample_index is None:
                self._first_sample_index = sample_index
            self.cooccurrence.update(labels, sample_index)
            if self._warmup:
                self._nursery_labels.difference_update(labels)
            self._last_sample_index = sample_index
            last_sample_index = sample_index

        if last_sample_index is None:
            return None
        if self.config.freeze_after_warmup and not self.config.start_in_warmup:
            return None

        self._warmup = False
        return self._full_recluster(
            sample_index=last_sample_index,
            reason="adwin_retrain",
            reset_on_no_change=False,
            record_event=False,
        )

    @property
    def partition(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(labels for _, labels in self._partition_snapshot(self._clusters))

    def watch_trigger_fires_from(self, sample_index: int) -> None:
        """Persist the first trigger fire at/after a known drift index."""
        self._trigger_watch_start = int(sample_index)
        self._first_watched_trigger_fire = None

    @property
    def diagnostics(self) -> Dict[str, object]:
        sample_index = self._last_sample_index
        return {
            "warmup": self._warmup,
            "global_trigger": self._global.diagnostic(sample_index),
            "cohesion_triggers": {
                cluster_id: trigger.diagnostic(sample_index)
                for cluster_id, trigger in sorted(self._cohesion.items())
            },
            "event_counts": dict(self._event_counts),
            "trigger_fire_counts": dict(self._trigger_fire_counts),
            "trigger_fire_history": tuple(self._trigger_fire_history),
            "trigger_fire_history_truncated": (
                sum(self._trigger_fire_counts.values())
                > len(self._trigger_fire_history)
            ),
            "trigger_watch": {
                "start_sample": self._trigger_watch_start,
                "first_fire": (
                    None if self._first_watched_trigger_fire is None
                    else dict(self._first_watched_trigger_fire)
                ),
            },
            "noop_recluster_counts": dict(self._noop_recluster_counts),
            "warning_messages": tuple(self._warning_messages),
            "nursery_labels": tuple(sorted(self._nursery_labels)),
            "nursery_ready_labels": tuple(sorted(self._nursery_ready)),
        }

    def update(
        self, y: Iterable[int], sample_index: int
    ) -> Optional[PartitionChangeEvent]:
        """Consume revealed labels and optionally return a repartition event.

        ``y`` may be a set/iterable of label indices or a length-``n_labels``
        binary indicator vector.  Stream sample indices must strictly increase;
        gaps are allowed and are reflected in every decay calculation.
        """

        sample_index = int(sample_index)
        if self._first_sample_index is None:
            self._first_sample_index = sample_index
        labels = self._normalize_labels(y)
        was_warmup = self._warmup
        self.cooccurrence.update(labels, sample_index)
        if was_warmup:
            # Labels observed during the initial evidence-gathering phase are
            # part of the declared universe, not late-arrival nursery labels.
            self._nursery_labels.difference_update(labels)
        elif self._nursery_labels:
            masses = self.cooccurrence.marginal_mass
            self._nursery_ready.update(
                label for label in self._nursery_labels
                if masses[label] >= self._nursery_min_mass
            )
        self._last_sample_index = sample_index

        self._global.observe_time(sample_index)
        for trigger in self._cohesion.values():
            trigger.observe_time(sample_index)

        if len(labels) >= 2:
            self._global.update(
                self._partition_fitness(labels), sample_index
            )

        if not self._warmup:
            active_counts = Counter(
                int(self._label_to_cluster[label]) for label in labels
            )
            for cluster_id, count in active_counts.items():
                trigger = self._cohesion.get(cluster_id)
                if trigger is not None:
                    trigger.update(1.0 if count >= 2 else 0.0, sample_index)

        event: Optional[PartitionChangeEvent] = None
        if self._warmup:
            if (
                self._global.effective_sample_size
                >= self.config.global_min_effective_samples
            ):
                self._warmup = False
                event = self._full_recluster(
                    sample_index=sample_index,
                    reason="warmup_complete",
                    reset_on_no_change=True,
                )
                # A no-op first clustering still starts a fresh normal-mode
                # cooldown for cohesion under the selected partition.
                if event is None:
                    self._reset_all_cohesion(sample_index)
            elif self._forced_recluster_due(sample_index):
                event = self._run_forced_recluster(sample_index, warmup=True)
        elif not self.config.freeze_after_warmup:
            # Split checks deliberately precede the global merge check.
            if self.config.enable_cohesion_trigger:
                for cluster_id in sorted(tuple(self._cohesion)):
                    trigger = self._cohesion.get(cluster_id)
                    if trigger is not None and trigger.significant_drop:
                        self._increment_count(
                            self._trigger_fire_counts, "cohesion"
                        )
                        event = self._local_split(
                            cluster_id=cluster_id,
                            sample_index=sample_index,
                        )
                        self._record_trigger_fire(
                            sample_index, "cohesion", event is not None
                        )
                        if event is not None:
                            break
            if (
                event is None
                and self.config.enable_global_trigger
                and self._global.significant_drop
            ):
                self._increment_count(
                    self._trigger_fire_counts, "global_fitness"
                )
                event = self._full_recluster(
                    sample_index=sample_index,
                    reason="global_fitness_drop",
                    reset_on_no_change=True,
                )
                self._record_trigger_fire(
                    sample_index, "global_fitness", event is not None
                )
            if event is None and self._forced_recluster_due(sample_index):
                event = self._run_forced_recluster(sample_index, warmup=False)

        self._emit_starvation_warnings(sample_index)
        return event

    def _record_trigger_fire(
        self, sample_index: int, reason: str, changed: bool,
    ) -> None:
        record = {
            "sample_index": int(sample_index),
            "reason": str(reason),
            "changed": bool(changed),
        }
        self._trigger_fire_history.append(record)
        if (
            self._trigger_watch_start is not None
            and sample_index >= self._trigger_watch_start
            and self._first_watched_trigger_fire is None
        ):
            self._first_watched_trigger_fire = dict(record)

    def _run_forced_recluster(
        self, sample_index: int, warmup: bool
    ) -> Optional[PartitionChangeEvent]:
        if warmup:
            self._warmup = False
        self._increment_count(self._trigger_fire_counts, "forced_interval")
        event = self._full_recluster(
            sample_index=sample_index,
            reason="warmup_forced_interval" if warmup else "forced_interval",
            reset_on_no_change=False,
        )
        self._record_trigger_fire(
            sample_index, "forced_interval", event is not None
        )
        if warmup and event is None:
            self._reset_all_cohesion(sample_index)
        return event

    def force_recluster(
        self, sample_index: Optional[int] = None, reason: str = "manual"
    ) -> Optional[PartitionChangeEvent]:
        """Explicitly run a full clustering pass on current affinities."""

        if sample_index is None:
            sample_index = self._last_sample_index
        if self._warmup:
            reason = "warmup_forced"
            self._warmup = False
        return self._full_recluster(
            sample_index=int(sample_index),
            reason=reason,
            reset_on_no_change=False,
        )

    def _normalize_labels(self, y: Iterable[int]) -> Set[int]:
        if isinstance(y, (set, frozenset)):
            return {int(value) for value in y}
        array = np.asarray(y if isinstance(y, np.ndarray) else list(y))
        if len(array) == self.n_labels and np.all(
            (array == 0) | (array == 1)
        ):
            return {int(value) for value in np.flatnonzero(array)}
        return {int(value) for value in array}

    def _partition_fitness(self, labels: Set[int]) -> float:
        counts = Counter(int(self._label_to_cluster[label]) for label in labels)
        within_pairs = sum(count * (count - 1) // 2 for count in counts.values())
        total_pairs = len(labels) * (len(labels) - 1) // 2
        return float(within_pairs) / float(total_pairs)

    def _forced_recluster_due(self, sample_index: int) -> bool:
        interval = self.config.forced_recluster_interval
        if interval is None:
            return False
        reference = self._last_full_recluster
        if reference is None:
            reference = self._first_sample_index
        return reference is not None and sample_index - reference >= interval

    def _full_recluster(
        self,
        sample_index: int,
        reason: str,
        reset_on_no_change: bool,
        record_event: bool = True,
    ) -> Optional[PartitionChangeEvent]:
        parts, backend = self._cluster_members(tuple(range(self.n_labels)))
        self._nursery_labels.difference_update(self._nursery_ready)
        self._nursery_ready.clear()
        self._last_full_recluster = sample_index
        if self._same_unidentified_partition(parts):
            if record_event:
                self._increment_count(self._noop_recluster_counts, reason)
            if reset_on_no_change:
                self._global.reset(sample_index)
            return None
        return self._apply_partition(
            new_parts=parts,
            sample_index=sample_index,
            reason=reason,
            backend=backend,
            record_event=record_event,
        )

    def _local_split(
        self,
        cluster_id: int,
        sample_index: int,
    ) -> Optional[PartitionChangeEvent]:
        members = self._clusters[cluster_id]
        parts, backend = self._cluster_members(members)
        released = self._nursery_ready.intersection(members)
        self._nursery_labels.difference_update(released)
        self._nursery_ready.difference_update(released)
        if len(parts) < 2 and self.config.local_split_fallback and len(members) >= 2:
            parts = _balanced_kmeans_parts(
                self.cooccurrence.affinities, members, n_parts=2
            )
            backend = backend + "+balanced_2means"
        if len(parts) < 2:
            self._increment_count(
                self._noop_recluster_counts, "cohesion_split"
            )
            self._cohesion[cluster_id].reset(sample_index)
            return None
        all_parts = [
            labels
            for current_id, labels in self._clusters.items()
            if current_id != cluster_id
        ]
        all_parts.extend(parts)
        return self._apply_partition(
            new_parts=all_parts,
            sample_index=sample_index,
            reason="cohesion_split",
            backend=backend,
        )

    def _cluster_members(
        self, members: Sequence[int]
    ) -> Tuple[List[Tuple[int, ...]], str]:
        members = tuple(sorted(int(label) for label in members))
        if len(members) <= 1:
            return [members], "singleton"
        affinity = self.cooccurrence.affinities
        submatrix = affinity[np.ix_(members, members)].copy()
        forced_nursery = self._nursery_labels - self._nursery_ready
        for local_index, label in enumerate(members):
            if label in forced_nursery:
                submatrix[local_index, :] = 0.0
                submatrix[:, local_index] = 0.0
        submatrix[submatrix <= self.config.edge_threshold] = 0.0
        method = self.config.cluster_method
        random_matched = method == "random_matched"
        if random_matched:
            method = "auto"
        communities: Optional[List[Tuple[int, ...]]] = None
        backend = "greedy_modularity"

        if float(np.triu(submatrix, 1).sum()) <= 0.0:
            communities = [(index,) for index in range(len(members))]
            backend = "isolated_singletons"
        elif method in {"auto", "louvain"}:
            import networkx as nx  # type: ignore

            graph = nx.Graph()
            graph.add_nodes_from(range(len(members)))
            for left in range(len(members) - 1):
                for right in range(left + 1, len(members)):
                    weight = float(submatrix[left, right])
                    if weight > 0.0:
                        graph.add_edge(left, right, weight=weight)
            detected = nx.community.louvain_communities(
                graph,
                weight="weight",
                resolution=self.config.resolution,
                seed=self.config.louvain_seed,
            )
            communities = [tuple(sorted(group)) for group in detected]
            communities.sort(key=lambda part: (part[0], len(part), part))
            backend = "networkx_louvain"
        else:
            communities = _greedy_modularity_communities(
                submatrix, resolution=self.config.resolution
            )
            backend = "greedy_modularity"

        parts = [tuple(members[index] for index in community) for community in communities]
        repaired: List[Tuple[int, ...]] = []
        used_repair = False
        for part in parts:
            if len(part) <= self.config.max_cluster_size:
                repaired.append(tuple(sorted(part)))
                continue
            n_parts = int(math.ceil(len(part) / self.config.max_cluster_size))
            repaired.extend(_balanced_kmeans_parts(affinity, part, n_parts))
            used_repair = True
        repaired.sort(key=lambda part: (part[0], len(part), part))
        if used_repair:
            backend += "+balanced_repair"
        if random_matched:
            fixed = [
                part for part in repaired
                if len(part) == 1 and part[0] in forced_nursery
            ]
            randomizable = [part for part in repaired if part not in fixed]
            sizes = [len(part) for part in randomizable]
            eligible_members = [
                label for label in members if label not in forced_nursery
            ]
            shuffled = np.asarray(eligible_members, dtype=np.int64).copy()
            member_seed = sum(
                (index + 1) * (label + 1)
                for index, label in enumerate(members)
            )
            rng = np.random.RandomState(
                (int(self.config.louvain_seed) + member_seed) % (2 ** 32 - 1)
            )
            rng.shuffle(shuffled)
            randomized = []
            start = 0
            for size in sizes:
                randomized.append(tuple(sorted(
                    int(label) for label in shuffled[start:start + size]
                )))
                start += size
            repaired = sorted(
                fixed + randomized,
                key=lambda part: (part[0], len(part), part),
            )
            backend += "+random_matched"
        return repaired, backend

    def _apply_partition(
        self,
        new_parts: Iterable[Iterable[int]],
        sample_index: int,
        reason: str,
        backend: str,
        record_event: bool = True,
    ) -> PartitionChangeEvent:
        normalized = self._normalize_parts(new_parts)
        old_clusters = dict(self._clusters)
        old_snapshot = self._partition_snapshot(old_clusters)
        old_ids = sorted(old_clusters)
        overlap = np.zeros((len(old_ids), len(normalized)), dtype=np.int64)
        old_sets = [set(old_clusters[cluster_id]) for cluster_id in old_ids]
        new_sets = [set(part) for part in normalized]
        for old_index, old_set in enumerate(old_sets):
            for new_index, new_set in enumerate(new_sets):
                overlap[old_index, new_index] = len(old_set & new_set)
        assigned_pairs = _maximum_overlap_pairs(overlap)
        old_for_new = {
            new_index: old_ids[old_index]
            for old_index, new_index in assigned_pairs
        }

        new_clusters: Dict[int, Tuple[int, ...]] = {}
        id_for_new_index: Dict[int, int] = {}
        for new_index, part in enumerate(normalized):
            cluster_id = old_for_new.get(new_index)
            if cluster_id is None:
                cluster_id = self._allocate_cluster_id()
            new_clusters[cluster_id] = part
            id_for_new_index[new_index] = cluster_id

        new_label_map = self._build_label_map(new_clusters)
        old_label_map = self._label_to_cluster.copy()
        moved: List[int] = []
        conditioning_changed: List[int] = []
        for label in range(self.n_labels):
            old_id = int(old_label_map[label])
            new_id = int(new_label_map[label])
            old_context = old_clusters[old_id]
            new_context = new_clusters[new_id]
            if old_context != new_context:
                conditioning_changed.append(label)
            if old_id != new_id:
                moved.append(label)

        preserved = tuple(
            sorted(
                cluster_id
                for cluster_id, labels in new_clusters.items()
                if old_clusters.get(cluster_id) == labels
            )
        )
        affected = tuple(
            sorted(
                (set(old_clusters) | set(new_clusters)) - set(preserved)
            )
        )
        carried = set(preserved)
        if reason not in {"warmup_complete", "cohesion_split"}:
            for old_index, new_index in assigned_pairs:
                # The matched successor retains at least half of the old
                # cluster, so its cohesion evidence remains representative of
                # the stable majority and can continue without a cold reset.
                overlap_size = int(overlap[old_index, new_index])
                if (
                    2 * overlap_size > len(old_sets[old_index])
                    and 2 * overlap_size > len(new_sets[new_index])
                ):
                    carried.add(id_for_new_index[new_index])
        carried = tuple(sorted(carried))
        old_cohesion = self._cohesion
        self._clusters = new_clusters
        self._label_to_cluster = new_label_map
        self._cohesion = {}
        for cluster_id, labels in new_clusters.items():
            if len(labels) < 2:
                continue
            if cluster_id in carried and cluster_id in old_cohesion:
                self._cohesion[cluster_id] = old_cohesion[cluster_id]
            else:
                new_trigger = self._new_trigger(
                    self.config.cluster_min_effective_samples
                )
                new_trigger.reset(sample_index)
                self._cohesion[cluster_id] = new_trigger
        self._global.reset(sample_index)

        event = PartitionChangeEvent(
            sample_index=sample_index,
            reason=reason,
            old_partition=old_snapshot,
            new_partition=self._partition_snapshot(new_clusters),
            moved_labels=tuple(moved),
            conditioning_changed_labels=tuple(conditioning_changed),
            preserved_cluster_ids=preserved,
            state_carried_cluster_ids=carried,
            affected_cluster_ids=affected,
            clustering_backend=backend,
        )
        if record_event:
            self._event_counts[reason] = self._event_counts.get(reason, 0) + 1
        return event

    def _normalize_parts(
        self, parts: Iterable[Iterable[int]]
    ) -> List[Tuple[int, ...]]:
        normalized = [tuple(sorted(map(int, part))) for part in parts]
        normalized.sort(key=lambda part: (part[0], len(part), part))
        return normalized

    def _same_unidentified_partition(
        self, parts: Iterable[Iterable[int]]
    ) -> bool:
        return {frozenset(part) for part in parts} == {
            frozenset(part) for part in self._clusters.values()
        }

    def _build_label_map(
        self, clusters: Mapping[int, Tuple[int, ...]]
    ) -> np.ndarray:
        mapping = np.full(self.n_labels, -1, dtype=np.int64)
        for cluster_id, labels in clusters.items():
            mapping[np.asarray(labels, dtype=np.int64)] = int(cluster_id)
        return mapping

    @staticmethod
    def _partition_snapshot(
        clusters: Mapping[int, Tuple[int, ...]]
    ) -> PartitionSnapshot:
        return tuple(
            (int(cluster_id), tuple(labels))
            for cluster_id, labels in sorted(clusters.items())
        )

    def _reset_all_cohesion(self, sample_index: int) -> None:
        self._cohesion = {}
        for cluster_id, labels in self._clusters.items():
            if len(labels) >= 2:
                trigger = self._new_trigger(
                    self.config.cluster_min_effective_samples
                )
                trigger.reset(sample_index)
                self._cohesion[cluster_id] = trigger

    @staticmethod
    def _increment_count(counts: Dict[str, int], key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    def _warning_horizon(self, trigger: WeightedHoeffdingMean) -> int:
        configured = self.config.disarmed_warning_after_samples
        if configured is not None:
            return configured
        return max(100, int(math.ceil(4.0 * trigger.min_effective_samples)))

    def _emit_starvation_warnings(self, sample_index: int) -> None:
        if self.config.freeze_after_warmup and not self._warmup:
            return
        blocks: List[Tuple[str, WeightedHoeffdingMean]] = []
        if self._warmup or self.config.enable_global_trigger:
            blocks.append(("global partition-fitness", self._global))
        if not self._warmup and self.config.enable_cohesion_trigger:
            blocks.extend(
                ("cohesion cluster {}".format(cluster_id), trigger)
                for cluster_id, trigger in sorted(self._cohesion.items())
            )
        for name, trigger in blocks:
            if trigger.armed or trigger.warning_emitted:
                continue
            if trigger.disarmed_since is None:
                continue
            elapsed = sample_index - trigger.disarmed_since
            if elapsed < self._warning_horizon(trigger):
                continue
            message = (
                "Label-cluster {} trigger remains disarmed after {} stream "
                "samples (n_eff={:.3f}, required={:.3f}); the stream may be "
                "starving this statistic of contributing samples."
            ).format(
                name,
                elapsed,
                trigger.effective_sample_size,
                trigger.min_effective_samples,
            )
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            self._warning_messages.append(message)
            trigger.warning_emitted = True

    def _warn_if_floor_is_unreachable(self) -> None:
        if self.config.decay_rate <= 0.0:
            return
        beta = 2.0 ** (-self.config.decay_rate)
        maximum = (1.0 + beta) / (1.0 - beta)
        floors = {
            "global": self.config.global_min_effective_samples,
            "cohesion": self.config.cluster_min_effective_samples,
        }
        for name, floor in floors.items():
            if floor <= maximum + 1e-9:
                continue
            message = (
                "Label-cluster {} n_eff floor {:.3f} exceeds the {:.3f} "
                "maximum attainable even with a contribution on every sample."
            ).format(name, floor, maximum)
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            self._warning_messages.append(message)


class PermutationMatchedPartitionManager:
    """Random groups with the learned reference's exact sizes and schedule.

    The reference consumes the original revealed labels and owns all affinity
    and trigger state. A single seeded permutation is applied to its final
    partitions, after size repairs and any rare-label bucketing. Keeping that
    permutation fixed also preserves cluster overlaps across changes, without
    introducing additional reshuffling or migration events.

    Trigger and nursery diagnostics describe the learned reference, not the
    permuted groups. This is a controlled comparison of group membership; the
    random groups deliberately do not choose their own adaptation schedule.
    """

    def __init__(self, reference: LabelClusterManager, seed: int) -> None:
        if isinstance(reference, PermutationMatchedPartitionManager):
            raise ValueError("A permutation-matched manager cannot be nested")
        if reference.config.cluster_method == "random_matched":
            raise ValueError(
                "The permutation-matched reference must use learned groups; "
                "do not combine random_label_clusters with "
                "cluster_method='random_matched'"
            )
        self.reference = reference
        self.permutation_seed = int(seed)
        permutation = np.random.RandomState(self.permutation_seed).permutation(
            reference.n_labels
        )
        self.label_permutation = tuple(int(label) for label in permutation)
        self._partition = self._map_parts(reference.partition)

    @property
    def n_labels(self) -> int:
        return self.reference.n_labels

    @property
    def config(self) -> LabelClusterConfig:
        return self.reference.config

    @property
    def partition(self) -> Tuple[Tuple[int, ...], ...]:
        return self._partition

    @property
    def diagnostics(self) -> Dict[str, object]:
        result = dict(self.reference.diagnostics)
        result["random_group_control"] = {
            "method": "fixed_label_permutation",
            "seed": self.permutation_seed,
            "reference_cluster_method": self.config.cluster_method,
            "exact_size_match": True,
            "size_match_stage": "after_bucketing",
            "event_schedule": "learned_reference",
            "trigger_statistics": "learned_reference",
        }
        return result

    def _map_labels(self, labels: Iterable[int]) -> Tuple[int, ...]:
        return tuple(sorted(self.label_permutation[label] for label in labels))

    def _map_parts(
        self, parts: Iterable[Iterable[int]]
    ) -> Tuple[Tuple[int, ...], ...]:
        # Preserve reference cluster-ID order for activation/model alignment.
        return tuple(self._map_labels(part) for part in parts)

    def _map_snapshot(self, snapshot: PartitionSnapshot) -> PartitionSnapshot:
        return tuple(
            (cluster_id, self._map_labels(labels))
            for cluster_id, labels in snapshot
        )

    def _map_event(self, event: PartitionChangeEvent) -> PartitionChangeEvent:
        return replace(
            event,
            old_partition=self._map_snapshot(event.old_partition),
            new_partition=self._map_snapshot(event.new_partition),
            moved_labels=self._map_labels(event.moved_labels),
            conditioning_changed_labels=self._map_labels(
                event.conditioning_changed_labels
            ),
            clustering_backend=event.clustering_backend + "+permutation_matched",
        )

    def update(
        self, y: Iterable[int], sample_index: int
    ) -> Optional[PartitionChangeEvent]:
        event = self.reference.update(y, sample_index)
        if event is None:
            return None
        mapped = self._map_event(event)
        self._partition = mapped.new_parts
        return mapped

    def watch_trigger_fires_from(self, sample_index: int) -> None:
        self.reference.watch_trigger_fires_from(sample_index)

    def reset_for_drift(self) -> None:
        self.reference.reset_for_drift()
        self._partition = self._map_parts(self.reference.partition)

    def retrain_from_window(
        self, observations: Iterable[Tuple[Iterable[int], int]]
    ) -> Optional[PartitionChangeEvent]:
        event = self.reference.retrain_from_window(observations)
        self._partition = self._map_parts(self.reference.partition)
        return None if event is None else self._map_event(event)
