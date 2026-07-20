"""Standalone two-stage predictors for label-clustered streaming models.

The module deliberately has no dependency on :mod:`DynED` so it can be wired
into the existing ensemble incrementally.  It contains three composition
layers:

``Stage1MicroClusterPredictor``
    Decayed feature-space micro-clusters which predict normalized cluster
    activation scores.
``OnlineBinaryRelevance``
    Portable per-label online logistic models with conditional training.
``TwoStageLabelClusterModel``
    A small orchestrator implementing gating, score combination, batch
    scoring, partition migration, and error diagnostics.

All public prediction methods are read-only.  In particular, lazy decay is
evaluated as a snapshot during prediction and is materialized only by
``train`` or an explicit partition-change operation.  Labels are zero-based.
"""

from __future__ import division

import math
import copy
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Partition = Tuple[Tuple[int, ...], ...]


def _strict_integer(value: Any, name: str = "value") -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a finite integer" % name)
    if not np.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("%s must be a finite integer" % name)
    return int(numeric)


def normalize_partition(partition: Sequence[Sequence[int]],
                        n_labels: int) -> Partition:
    """Return a deterministic, validated partition of ``range(n_labels)``."""
    if partition is None:
        raise ValueError("partition must not be None")
    if int(n_labels) < 1:
        raise ValueError("n_labels must be positive")

    clusters = []
    seen = set()
    for cluster_index, cluster in enumerate(partition):
        labels = tuple(sorted(
            _strict_integer(label, "partition label") for label in cluster
        ))
        if not labels:
            raise ValueError("partition clusters must be non-empty")
        if len(set(labels)) != len(labels):
            raise ValueError("cluster %d contains duplicate labels" % cluster_index)
        for label in labels:
            if label < 0 or label >= n_labels:
                raise ValueError("label %d is outside [0, %d)" % (label, n_labels))
            if label in seen:
                raise ValueError("label %d occurs in more than one cluster" % label)
            seen.add(label)
        clusters.append(labels)

    expected = set(range(int(n_labels)))
    if seen != expected:
        missing = tuple(sorted(expected - seen))
        raise ValueError("partition does not cover all labels; missing=%r" % (missing,))
    return tuple(clusters)


def label_to_cluster(partition: Sequence[Sequence[int]],
                     n_labels: int) -> np.ndarray:
    """Map each label to its cluster index."""
    normalized = normalize_partition(partition, n_labels)
    mapping = np.empty(n_labels, dtype=np.int64)
    for cluster_index, cluster in enumerate(normalized):
        mapping[np.asarray(cluster, dtype=np.int64)] = cluster_index
    return mapping


def positive_label_mask(y: Iterable[int], n_labels: int) -> np.ndarray:
    """Normalize a dense binary target or an iterable of positive indices.

    A set is always interpreted as label indices.  Other one-dimensional
    inputs of length ``n_labels`` containing only zero/one values are treated
    as dense indicators; all remaining iterables are treated as indices.
    """
    if isinstance(y, (set, frozenset)):
        indices = list(y)
        dense = None
    else:
        try:
            arr = np.asarray(y)
            if arr.ndim == 0:
                arr = np.asarray(list(y))
        except Exception:
            arr = np.asarray(list(y))
        if arr.ndim != 1:
            raise ValueError("y must be one-dimensional")
        is_dense = False
        if arr.size == n_labels:
            try:
                numeric = arr.astype(np.float64)
            except (TypeError, ValueError):
                numeric = None
            is_dense = (
                numeric is not None
                and np.all(np.isfinite(numeric))
                and np.all((numeric == 0.0) | (numeric == 1.0))
            )
        if is_dense:
            dense = numeric.astype(bool)
            indices = []
        else:
            dense = None
            indices = arr.tolist()

    if dense is not None:
        return dense

    mask = np.zeros(n_labels, dtype=bool)
    for raw_label in indices:
        try:
            numeric_label = float(raw_label)
        except (TypeError, ValueError):
            raise ValueError("label indices must be finite integers")
        if not np.isfinite(numeric_label) or not numeric_label.is_integer():
            raise ValueError("label indices must be finite integers")
        label = int(numeric_label)
        if label < 0 or label >= n_labels:
            raise ValueError("label %d is outside [0, %d)" % (label, n_labels))
        mask[label] = True
    return mask


def meta_label_vector(y: Iterable[int], partition: Sequence[Sequence[int]],
                      n_labels: int) -> np.ndarray:
    """Build the cluster-activation target for one multi-label observation."""
    normalized = normalize_partition(partition, n_labels)
    positives = positive_label_mask(y, n_labels)
    return np.asarray(
        [bool(np.any(positives[np.asarray(cluster, dtype=np.int64)]))
         for cluster in normalized],
        dtype=np.float64,
    )


def _as_feature_vector(x: Sequence[float],
                       n_features: Optional[int] = None) -> np.ndarray:
    vector = np.asarray(x, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("x must be a one-dimensional feature vector")
    if n_features is not None and vector.size != int(n_features):
        raise ValueError("x has %d features; expected %d" %
                         (vector.size, int(n_features)))
    if not np.all(np.isfinite(vector)):
        raise ValueError("x must contain only finite values")
    return vector


def _stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class OnlineFeatureStandardizer:
    """Lazily decayed online per-feature mean and variance.

    ``transform`` never changes state.  ``update`` applies fading
    ``2 ** (-decay_rate * delta_t)`` before adding the new observation.
    Features without a usable historical variance are centered but use unit
    scale, avoiding the unstable division common during cold start.
    """

    def __init__(self, n_features: Optional[int] = None,
                 decay_rate: float = 0.25,
                 variance_floor: float = 1e-12) -> None:
        if (not np.isfinite(float(decay_rate)) or
                float(decay_rate) < 0.0):
            raise ValueError("decay_rate must be finite and non-negative")
        if variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        self.n_features = None if n_features is None else int(n_features)
        self.decay_rate = float(decay_rate)
        self.variance_floor = float(variance_floor)
        self.weight = 0.0
        self.feature_sum = None  # type: Optional[np.ndarray]
        self.feature_sum_sq = None  # type: Optional[np.ndarray]
        self.last_timestamp = None  # type: Optional[int]
        self.n_updates = 0

    def _ensure_dimension(self, x: np.ndarray) -> None:
        if self.n_features is None:
            self.n_features = int(x.size)
        elif x.size != self.n_features:
            raise ValueError("x has %d features; expected %d" %
                             (x.size, self.n_features))
        if self.feature_sum is None:
            self.feature_sum = np.zeros(self.n_features, dtype=np.float64)
            self.feature_sum_sq = np.zeros(self.n_features, dtype=np.float64)

    def _decay_factor(self, timestamp: int) -> float:
        if self.last_timestamp is None:
            return 1.0
        delta = int(timestamp) - self.last_timestamp
        if delta < 0:
            raise ValueError("timestamps must be non-decreasing")
        return 2.0 ** (-self.decay_rate * delta)

    def mean_variance(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.n_features is None:
            return (np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64))
        if self.weight <= 0.0 or self.feature_sum is None:
            return (np.zeros(self.n_features, dtype=np.float64),
                    np.zeros(self.n_features, dtype=np.float64))
        mean = self.feature_sum / self.weight
        variance = self.feature_sum_sq / self.weight - mean * mean
        return mean.copy(), np.maximum(variance, 0.0)

    def transform(self, x: Sequence[float]) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            # _as_feature_vector cannot infer into object state: reads remain
            # strictly non-mutating.
            return vector.copy()
        if self.weight <= 0.0:
            return vector.copy()
        mean, variance = self.mean_variance()
        scale = np.ones_like(variance)
        usable = variance > self.variance_floor
        scale[usable] = np.sqrt(variance[usable])
        return (vector - mean) / scale

    def update(self, x: Sequence[float], timestamp: int) -> None:
        vector = _as_feature_vector(x, self.n_features)
        self._ensure_dimension(vector)
        factor = self._decay_factor(int(timestamp))
        self.weight *= factor
        self.feature_sum *= factor
        self.feature_sum_sq *= factor
        self.weight += 1.0
        self.feature_sum += vector
        self.feature_sum_sq += vector * vector
        self.last_timestamp = int(timestamp)
        self.n_updates += 1

    def diagnostics(self) -> Dict[str, Any]:
        mean, variance = self.mean_variance()
        return {
            "decay_rate": float(self.decay_rate),
            "weight": float(self.weight),
            "mean": mean,
            "variance": variance,
            "last_timestamp": self.last_timestamp,
            "n_updates": int(self.n_updates),
        }


@dataclass
class MicroCluster:
    """A lazily decayed feature/meta-label sufficient-statistic block."""

    identifier: int
    cf1: np.ndarray
    cf2: np.ndarray
    weight: float
    meta_mass: np.ndarray
    label_mass: np.ndarray
    last_timestamp: int

    @classmethod
    def from_observation(cls, identifier: int, x: np.ndarray,
                         meta_target: np.ndarray, label_target: np.ndarray,
                         timestamp: int) -> "MicroCluster":
        return cls(
            identifier=int(identifier),
            cf1=x.astype(np.float64, copy=True),
            cf2=(x * x).astype(np.float64, copy=True),
            weight=1.0,
            meta_mass=meta_target.astype(np.float64, copy=True),
            label_mass=label_target.astype(np.float64, copy=True),
            last_timestamp=int(timestamp),
        )

    @property
    def center(self) -> np.ndarray:
        return self.cf1 / max(self.weight, np.finfo(np.float64).tiny)

    @property
    def p_meta(self) -> np.ndarray:
        return np.clip(
            self.meta_mass / max(self.weight, np.finfo(np.float64).tiny),
            0.0, 1.0,
        )

    @property
    def p(self) -> np.ndarray:
        return np.clip(
            self.label_mass / max(self.weight, np.finfo(np.float64).tiny),
            0.0, 1.0,
        )

    @property
    def radius(self) -> float:
        mean = self.center
        variance = np.maximum(self.cf2 / self.weight - mean * mean, 0.0)
        if variance.size == 0:
            return 0.0
        # Nguyen et al. define a cluster's radius as the maximum standard
        # deviation over features (not the Euclidean norm of all deviations).
        return float(math.sqrt(float(np.max(variance))))

    def decay_factor(self, timestamp: int, decay_rate: float) -> float:
        delta = int(timestamp) - self.last_timestamp
        if delta < 0:
            raise ValueError("timestamps must be non-decreasing")
        return 2.0 ** (-float(decay_rate) * delta)

    def effective_weight(self, timestamp: int, decay_rate: float) -> float:
        return self.weight * self.decay_factor(timestamp, decay_rate)

    def decay_to(self, timestamp: int, decay_rate: float) -> None:
        factor = self.decay_factor(timestamp, decay_rate)
        self.cf1 *= factor
        self.cf2 *= factor
        self.weight *= factor
        self.meta_mass *= factor
        self.label_mass *= factor
        self.last_timestamp = int(timestamp)

    def projected_radius(self, x: np.ndarray, timestamp: int,
                         decay_rate: float) -> float:
        factor = self.decay_factor(timestamp, decay_rate)
        weight = self.weight * factor + 1.0
        cf1 = self.cf1 * factor + x
        cf2 = self.cf2 * factor + x * x
        mean = cf1 / weight
        variance = np.maximum(cf2 / weight - mean * mean, 0.0)
        if variance.size == 0:
            return 0.0
        return float(math.sqrt(float(np.max(variance))))

    def absorb(self, x: np.ndarray, meta_target: np.ndarray,
               label_target: np.ndarray, timestamp: int,
               decay_rate: float) -> None:
        self.decay_to(timestamp, decay_rate)
        self.cf1 += x
        self.cf2 += x * x
        self.weight += 1.0
        self.meta_mass += meta_target
        self.label_mass += label_target

    def remap_meta(self, partition: Partition) -> None:
        label_probabilities = self.p
        probabilities = np.asarray(
            [min(1.0, float(np.sum(label_probabilities[list(cluster)])))
             for cluster in partition],
            dtype=np.float64,
        )
        self.meta_mass = probabilities * self.weight


class Stage1MicroClusterPredictor:
    """Decayed K-nearest-mature-micro-cluster meta-label predictor."""

    def __init__(self, n_labels: int,
                 partition: Optional[Sequence[Sequence[int]]] = None,
                 n_features: Optional[int] = None,
                 decay_rate: float = 0.25,
                 k_neighbors: int = 3,
                 mature_weight: float = 3.0,
                 theta: Optional[float] = None,
                 binary_features: bool = False,
                 standardize: bool = True,
                 standardizer_decay: Optional[float] = None,
                 theta_warmup: int = 100,
                 theta_quantile: float = 0.75,
                 distance_weighting: bool = False,
                 distance_epsilon: float = 1e-9,
                 prune_weight: float = 1e-8) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        if decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be positive")
        if mature_weight < 0.0:
            raise ValueError("mature_weight must be non-negative")
        if theta is not None and theta < 0.0:
            raise ValueError("theta must be non-negative")
        if theta_warmup < 1:
            raise ValueError("theta_warmup must be positive")
        if not 0.0 <= theta_quantile <= 1.0:
            raise ValueError("theta_quantile must lie in [0, 1]")
        if distance_epsilon <= 0.0:
            raise ValueError("distance_epsilon must be positive")
        if prune_weight < 0.0:
            raise ValueError("prune_weight must be non-negative")

        self.n_labels = int(n_labels)
        self.n_features = None if n_features is None else int(n_features)
        self.decay_rate = float(decay_rate)
        self.k_neighbors = int(k_neighbors)
        self.mature_weight = float(mature_weight)
        self.binary_features = bool(binary_features)
        self.standardize = bool(standardize and not binary_features)
        # Direct Stage1 callers retain the historical None => feature-decay
        # behavior. The public facade always supplies its independent scaler
        # rate, whose default is cumulative.
        standardizer_rate = (
            self.decay_rate if standardizer_decay is None
            else float(standardizer_decay)
        )
        self.standardizer = OnlineFeatureStandardizer(
            n_features=self.n_features,
            decay_rate=standardizer_rate,
        )

        self._theta_fixed = theta is not None or self.binary_features
        self.theta = float(0.495 if theta is None else theta)
        self.theta_warmup = int(theta_warmup)
        self.theta_quantile = float(theta_quantile)
        self._theta_distances = []  # type: List[float]
        self.theta_calibration_restarts = 0
        self.distance_weighting = bool(distance_weighting)
        self.distance_epsilon = float(distance_epsilon)
        self.prune_weight = float(prune_weight)

        self.micro_clusters = []  # type: List[MicroCluster]
        self._next_cluster_identifier = 0
        self.n_samples = 0
        self.partition = (None if partition is None
                          else normalize_partition(partition, self.n_labels))

    @property
    def theta_calibrated(self) -> bool:
        return self._theta_fixed or len(self._theta_distances) >= self.theta_warmup

    def transform_features(self, x: Sequence[float]) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        if self.standardize:
            return self.standardizer.transform(vector)
        return vector.copy()

    def _partition_for_read(self,
                            partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if self.partition is not None and normalized != self.partition:
            raise ValueError(
                "partition differs from learned state; call on_partition_change first"
            )
        return normalized

    def _partition_for_train(self,
                             partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if self.partition is None:
            self.partition = normalized
        elif normalized != self.partition:
            raise ValueError(
                "partition differs from learned state; call on_partition_change first"
            )
        return normalized

    def _effective_snapshot(self, cluster: MicroCluster,
                            timestamp: int) -> Tuple[float, np.ndarray,
                                                     np.ndarray]:
        # Center and probabilities are invariant to a common lazy-decay factor.
        return (
            cluster.effective_weight(timestamp, self.decay_rate),
            cluster.center,
            cluster.p_meta,
        )

    def predict_scores_transformed(
            self, x: Sequence[float], partition: Sequence[Sequence[int]],
            timestamp: Optional[int] = None) -> np.ndarray:
        """Score cluster activation from an already transformed feature row."""
        normalized = self._partition_for_read(partition)
        vector = _as_feature_vector(x, self.n_features)
        if len(normalized) == 1:
            # The frozen design's flat-BR golden anchor.
            return np.ones(1, dtype=np.float64)

        # A read predicts the next stream arrival, whose lazy-decay timestamp
        # is one beyond the last completed training update.
        prediction_time = self.n_samples + 1 if timestamp is None else int(timestamp)
        candidates = []
        for cluster in self.micro_clusters:
            weight, center, probabilities = self._effective_snapshot(
                cluster, prediction_time
            )
            if weight + 1e-15 < self.mature_weight:
                continue
            distance = float(np.linalg.norm(vector - center))
            candidates.append(
                (distance, cluster.identifier, weight, probabilities)
            )

        if not candidates:
            return np.zeros(len(normalized), dtype=np.float64)
        candidates.sort(key=lambda item: (item[0], item[1]))
        nearest = candidates[:self.k_neighbors]

        numerator = np.zeros(len(normalized), dtype=np.float64)
        denominator = 0.0
        for distance, _, weight, probabilities in nearest:
            if probabilities.size != len(normalized):
                raise RuntimeError("micro-cluster meta state is not remapped")
            neighbor_weight = weight
            if self.distance_weighting:
                neighbor_weight /= distance + self.distance_epsilon
            numerator += neighbor_weight * probabilities
            denominator += neighbor_weight
        if denominator <= 0.0:
            return np.zeros(len(normalized), dtype=np.float64)
        return np.clip(numerator / denominator, 0.0, 1.0)

    def predict_scores(self, x: Sequence[float],
                       partition: Sequence[Sequence[int]]) -> np.ndarray:
        """Return normalized stage-1 scores without changing model state."""
        transformed = self.transform_features(x)
        return self.predict_scores_transformed(transformed, partition)

    def predict_scores_batch(
            self, X: Iterable[Sequence[float]],
            partition: Sequence[Sequence[int]]) -> np.ndarray:
        rows = [self.predict_scores(x, partition) for x in X]
        if not rows:
            return np.zeros((0, len(normalize_partition(
                partition, self.n_labels))), dtype=np.float64)
        return np.vstack(rows)

    def _prune(self, timestamp: int) -> None:
        retained = []
        for cluster in self.micro_clusters:
            cluster.decay_to(timestamp, self.decay_rate)
            if cluster.weight >= self.prune_weight:
                retained.append(cluster)
        self.micro_clusters = retained

    def _record_theta_distance(self, distance: float) -> None:
        if self._theta_fixed or len(self._theta_distances) >= self.theta_warmup:
            return
        self._theta_distances.append(float(distance))
        if len(self._theta_distances) == self.theta_warmup:
            calibrated = float(np.quantile(
                np.asarray(self._theta_distances, dtype=np.float64),
                self.theta_quantile,
            ))
            self.theta = max(calibrated, np.finfo(np.float64).eps)

    def _new_micro_cluster(self, x: np.ndarray, meta_target: np.ndarray,
                           label_target: np.ndarray, timestamp: int) -> None:
        self.micro_clusters.append(MicroCluster.from_observation(
            self._next_cluster_identifier,
            x,
            meta_target,
            label_target,
            timestamp,
        ))
        self._next_cluster_identifier += 1

    def _update_micro_clusters(self, x: np.ndarray, meta_target: np.ndarray,
                               label_target: np.ndarray,
                               timestamp: int) -> None:
        self._prune(timestamp)
        if not self.micro_clusters:
            self._new_micro_cluster(x, meta_target, label_target, timestamp)
            return

        distances = []
        mature = []
        immature = []
        for cluster in self.micro_clusters:
            item = (
                float(np.linalg.norm(x - cluster.center)),
                cluster.identifier,
                cluster,
            )
            distances.append(item)
            if cluster.weight + 1e-15 >= self.mature_weight:
                mature.append(item)
            else:
                immature.append(item)
        distances.sort(key=lambda item: (item[0], item[1]))
        mature.sort(key=lambda item: (item[0], item[1]))
        immature.sort(key=lambda item: (item[0], item[1]))
        nearest_distance = distances[0][0]
        was_calibrated = self.theta_calibrated
        self._record_theta_distance(nearest_distance)
        if not was_calibrated and self.theta_calibrated:
            # The provisional binary-radius clusters used to collect numeric
            # warm-up distances are badly fragmented by construction.  Start
            # the feature partition afresh under the calibrated radius; the
            # label partition is still in its longer warm-up at the defaults.
            self.micro_clusters = []
            self.theta_calibration_restarts += 1
            self._new_micro_cluster(
                x, meta_target, label_target, timestamp
            )
            return

        # Algorithm 1 tries the nearest mature cluster first.  Only when that
        # merge violates theta does it try the nearest immature cluster.
        for candidate_group in (mature, immature):
            if not candidate_group:
                continue
            nearest = candidate_group[0][2]
            projected_radius = nearest.projected_radius(
                x, timestamp, self.decay_rate
            )
            if projected_radius <= self.theta + 1e-15:
                nearest.absorb(
                    x, meta_target, label_target, timestamp, self.decay_rate
                )
                return
        self._new_micro_cluster(x, meta_target, label_target, timestamp)

    def train(self, x: Sequence[float], y: Iterable[int],
              partition: Sequence[Sequence[int]]) -> np.ndarray:
        """Update stage 1 and return the pre-update transformed feature row.

        Returning the row lets the orchestrator train stage 2 in exactly the
        same feature coordinate system without a second mutable standardizer.
        """
        normalized = self._partition_for_train(partition)
        raw = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(raw.size)
        transformed = self.transform_features(raw)
        positives = positive_label_mask(y, self.n_labels)
        meta_target = np.asarray(
            [bool(np.any(positives[list(cluster)])) for cluster in normalized],
            dtype=np.float64,
        )
        timestamp = self.n_samples + 1
        self._update_micro_clusters(
            transformed, meta_target, positives.astype(np.float64), timestamp
        )
        if self.standardize:
            self.standardizer.update(raw, timestamp)
        self.n_samples = timestamp
        return transformed

    partial_fit = train

    def on_partition_change(
            self, old_partition: Sequence[Sequence[int]],
            new_partition: Sequence[Sequence[int]],
            moved_labels: Optional[Iterable[int]] = None) -> None:
        """Approximate-remap every micro-cluster's meta distribution.

        ``moved_labels`` is accepted for a uniform integration API; the
        marginal-based remap necessarily considers every new cluster.
        """
        del moved_labels
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if self.partition is not None and old_normalized != self.partition:
            raise ValueError("old_partition does not match learned state")
        for cluster in self.micro_clusters:
            cluster.remap_meta(new_normalized)
        self.partition = new_normalized

    def diagnostics(self) -> Dict[str, Any]:
        weights = np.asarray(
            [cluster.effective_weight(self.n_samples, self.decay_rate)
             for cluster in self.micro_clusters],
            dtype=np.float64,
        )
        mature = int(np.sum(weights + 1e-15 >= self.mature_weight))
        return {
            "n_samples": int(self.n_samples),
            "feature_decay": float(self.decay_rate),
            "feature_scaler_decay": float(self.standardizer.decay_rate),
            "micro_cluster_count": int(len(self.micro_clusters)),
            "mature_micro_cluster_count": mature,
            "micro_cluster_weights": weights,
            "theta": float(self.theta),
            "theta_calibrated": bool(self.theta_calibrated),
            "theta_calibration_restarts": int(
                self.theta_calibration_restarts
            ),
            "partition": self.partition,
            "standardizer": self.standardizer.diagnostics(),
        }


class DecayedMean:
    """Weighted mean and effective sample size under exponential fading."""

    def __init__(self, decay_rate: float = 0.001,
                 delta: float = 0.05) -> None:
        if decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        self.decay_rate = float(decay_rate)
        self.delta = float(delta)
        self.value_sum = 0.0
        self.weight_sum = 0.0
        self.weight_sq_sum = 0.0
        self.last_timestamp = None  # type: Optional[int]

    def update(self, value: float, timestamp: int) -> None:
        if not np.isfinite(value):
            raise ValueError("value must be finite")
        if self.last_timestamp is None:
            factor = 1.0
        else:
            gap = int(timestamp) - self.last_timestamp
            if gap < 0:
                raise ValueError("timestamps must be non-decreasing")
            factor = 2.0 ** (-self.decay_rate * gap)
        self.value_sum = factor * self.value_sum + float(value)
        self.weight_sum = factor * self.weight_sum + 1.0
        self.weight_sq_sum = factor * factor * self.weight_sq_sum + 1.0
        self.last_timestamp = int(timestamp)

    @property
    def mean(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return self.value_sum / self.weight_sum

    @property
    def effective_sample_size(self) -> float:
        if self.weight_sq_sum <= 0.0:
            return 0.0
        return self.weight_sum * self.weight_sum / self.weight_sq_sum

    def hoeffding_bound(self, value_range: float = 1.0) -> float:
        n_eff = self.effective_sample_size
        if n_eff <= 0.0:
            return float("inf")
        return float(value_range) * math.sqrt(
            math.log(1.0 / self.delta) / (2.0 * n_eff)
        )

    def reset(self) -> None:
        self.value_sum = 0.0
        self.weight_sum = 0.0
        self.weight_sq_sum = 0.0
        self.last_timestamp = None


@dataclass(frozen=True)
class GateSelection:
    gated_clusters: Tuple[int, ...]
    threshold_clusters: Tuple[int, ...]
    top_r_clusters: Tuple[int, ...]
    r: int
    threshold: float
    cardinality_mean: float
    cardinality_bound: float
    effective_sample_size: float


class GateWidthTracker:
    """Recall-greedy threshold-union-top-r gate with adaptive ``r``."""

    def __init__(self, threshold: float = 0.05, r_margin: int = 1,
                 decay_rate: float = 0.001, delta: float = 0.05,
                 initial_cardinality: int = 1) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must lie in [0, 1]")
        if r_margin < 0:
            raise ValueError("r_margin must be non-negative")
        if initial_cardinality < 0:
            raise ValueError("initial_cardinality must be non-negative")
        self.threshold = float(threshold)
        self.r_margin = int(r_margin)
        self.initial_cardinality = int(initial_cardinality)
        self.mean_tracker = DecayedMean(decay_rate, delta)
        self._r = None  # type: Optional[int]
        self.n_updates = 0

    def r_for(self, n_clusters: int) -> int:
        if n_clusters < 1:
            return 0
        if self._r is None:
            candidate = self.initial_cardinality + self.r_margin
        else:
            candidate = self._r
        return int(np.clip(candidate, 1, n_clusters))

    def update(self, active_cluster_count: int, n_clusters: int,
               timestamp: int) -> int:
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        if active_cluster_count < 0 or active_cluster_count > n_clusters:
            raise ValueError("active_cluster_count is outside [0, n_clusters]")
        # A fraction has the stable [0, 1] range needed to carry evidence
        # across changes in the number of clusters.
        self.mean_tracker.update(
            float(active_cluster_count) / float(n_clusters), timestamp
        )
        current_r = self.r_for(n_clusters)
        estimate_without_margin = max(0, current_r - self.r_margin)
        estimated_count = self.mean_tracker.mean * float(n_clusters)
        bound = self.mean_tracker.hoeffding_bound(1.0) * float(n_clusters)
        if abs(estimated_count - estimate_without_margin) > bound:
            rounded_mean = int(np.rint(estimated_count))
            self._r = int(np.clip(
                rounded_mean + self.r_margin, 1, n_clusters
            ))
        elif self._r is None:
            self._r = current_r
        else:
            self._r = int(np.clip(self._r, 1, n_clusters))
        self.n_updates += 1
        return self.r_for(n_clusters)

    def on_partition_change(self, n_clusters: int) -> int:
        """Carry normalized cardinality evidence into a new partition."""
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        if self.mean_tracker.effective_sample_size > 0.0:
            estimated_count = self.mean_tracker.mean * float(n_clusters)
            self._r = int(np.clip(
                int(np.rint(estimated_count)) + self.r_margin,
                1,
                n_clusters,
            ))
        else:
            self._r = self.r_for(n_clusters)
        return self._r

    def select(self, scores: Sequence[float]) -> GateSelection:
        score_array = np.asarray(scores, dtype=np.float64)
        if score_array.ndim != 1 or score_array.size < 1:
            raise ValueError("scores must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(score_array)):
            raise ValueError("scores must be finite")
        n_clusters = int(score_array.size)
        r_value = self.r_for(n_clusters)
        indices = np.arange(n_clusters, dtype=np.int64)
        order = np.lexsort((indices, -score_array))
        top_r = tuple(sorted(int(index) for index in order[:r_value]))
        threshold_clusters = tuple(
            int(index) for index in np.flatnonzero(
                score_array >= self.threshold
            )
        )
        gated = tuple(sorted(set(top_r).union(threshold_clusters)))
        return GateSelection(
            gated_clusters=gated,
            threshold_clusters=threshold_clusters,
            top_r_clusters=top_r,
            r=r_value,
            threshold=self.threshold,
            cardinality_mean=float(self.mean_tracker.mean * n_clusters),
            cardinality_bound=float(
                self.mean_tracker.hoeffding_bound(1.0) * n_clusters),
            effective_sample_size=float(
                self.mean_tracker.effective_sample_size),
        )

    def reset(self, n_clusters: Optional[int] = None) -> None:
        self.mean_tracker.reset()
        self._r = None
        self.n_updates = 0
        if n_clusters is not None and n_clusters > 0:
            self._r = self.r_for(int(n_clusters))

    def diagnostics(self, n_clusters: int) -> Dict[str, Any]:
        return {
            "r": self.r_for(n_clusters),
            "r_margin": self.r_margin,
            "threshold": self.threshold,
            "meta_cardinality_mean": float(
                self.mean_tracker.mean * n_clusters
            ),
            "meta_cardinality_bound": float(
                self.mean_tracker.hoeffding_bound(1.0) * n_clusters),
            "effective_sample_size": float(
                self.mean_tracker.effective_sample_size),
            "n_updates": int(self.n_updates),
        }


class OnlineLogisticRegression:
    """Small deterministic binary logistic model trained by online SGD."""

    def __init__(self, n_features: Optional[int] = None,
                 learning_rate: float = 0.05,
                 l2: float = 0.0,
                 drift_learning_rate_boost: float = 2.0,
                 drift_adaptation_updates: int = 20) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be non-negative")
        if drift_learning_rate_boost < 1.0:
            raise ValueError("drift_learning_rate_boost must be at least 1")
        if drift_adaptation_updates < 0:
            raise ValueError("drift_adaptation_updates cannot be negative")
        self.n_features = None if n_features is None else int(n_features)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.drift_learning_rate_boost = float(drift_learning_rate_boost)
        self.drift_adaptation_updates = int(drift_adaptation_updates)
        self.drift_updates_remaining = 0
        self.weights = (None if self.n_features is None else
                        np.zeros(self.n_features, dtype=np.float64))
        self.bias = 0.0
        self.n_updates = 0
        self.positive_updates = 0
        self.negative_updates = 0
        self.drift_count = 0

    def _features(self, x: Sequence[float], initialize: bool) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            if not initialize:
                return vector
            self.n_features = int(vector.size)
            self.weights = np.zeros(self.n_features, dtype=np.float64)
        return vector

    def predict_proba(self, x: Sequence[float]) -> float:
        vector = self._features(x, initialize=False)
        if self.weights is None:
            return 0.5
        return _stable_sigmoid(float(np.dot(self.weights, vector) + self.bias))

    def partial_fit(self, x: Sequence[float], target: int) -> "OnlineLogisticRegression":
        if int(target) not in (0, 1):
            raise ValueError("target must be binary")
        vector = self._features(x, initialize=True)
        probability = self.predict_proba(vector)
        error = probability - int(target)
        gradient = error * vector + self.l2 * self.weights
        learning_rate = self.learning_rate
        if self.drift_updates_remaining > 0:
            learning_rate *= self.drift_learning_rate_boost
            self.drift_updates_remaining -= 1
        self.weights -= learning_rate * gradient
        self.bias -= learning_rate * error
        self.n_updates += 1
        if int(target) == 1:
            self.positive_updates += 1
        else:
            self.negative_updates += 1
        return self

    def mark_drift(self) -> None:
        """Warm-start a short adaptation burst after a labeled migration."""
        self.drift_count += 1
        self.drift_updates_remaining = max(
            self.drift_updates_remaining, self.drift_adaptation_updates
        )


class OnlineBinaryRelevance:
    """Per-label models trained only when their true cluster is active."""

    def __init__(self, n_labels: int, n_features: Optional[int] = None,
                 learning_rate: float = 0.05, l2: float = 0.0,
                 model_factory: Optional[Callable[[int], Any]] = None,
                 drift_response: Optional[Callable[[int, Any], None]] = None,
                 drift_learning_rate_boost: float = 2.0,
                 drift_adaptation_updates: int = 20) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        self.n_labels = int(n_labels)
        self.n_features = None if n_features is None else int(n_features)
        if model_factory is None:
            def factory(_label: int) -> OnlineLogisticRegression:
                return OnlineLogisticRegression(
                    n_features=self.n_features,
                    learning_rate=learning_rate,
                    l2=l2,
                    drift_learning_rate_boost=drift_learning_rate_boost,
                    drift_adaptation_updates=drift_adaptation_updates,
                )
            model_factory = factory
        self.models = [model_factory(label) for label in range(self.n_labels)]
        self._model_prototypes = [copy.deepcopy(model) for model in self.models]
        self.drift_response = drift_response
        self.migration_counts = np.zeros(self.n_labels, dtype=np.int64)
        self.migration_hook_errors = deque(maxlen=100)
        self.n_training_samples = 0
        self.total_model_updates = 0

    def reset_labels(self, labels: Iterable[int]) -> Tuple[int, ...]:
        """Restore never-observed nursery labels to genuinely fresh learners."""
        reset = tuple(sorted(set(int(label) for label in labels)))
        for label in reset:
            if label < 0 or label >= self.n_labels:
                raise ValueError("label %d is out of range" % label)
            self.models[label] = copy.deepcopy(self._model_prototypes[label])
        return reset

    @staticmethod
    def _model_probability(model: Any, x: np.ndarray) -> float:
        value = np.asarray(model.predict_proba(x), dtype=np.float64)
        if value.ndim == 0:
            probability = float(value)
        else:
            flat = value.ravel()
            if flat.size == 0:
                raise ValueError("model returned an empty probability")
            probability = float(flat[-1])
        if not np.isfinite(probability):
            raise ValueError("model returned a non-finite probability")
        return float(np.clip(probability, 0.0, 1.0))

    def predict_proba(self, x: Sequence[float],
                      labels: Optional[Iterable[int]] = None) -> np.ndarray:
        """Score all labels, or only ``labels`` (others are returned as zero)."""
        vector = _as_feature_vector(x, self.n_features)
        if labels is None:
            selected = tuple(range(self.n_labels))
        else:
            selected = tuple(sorted(set(int(label) for label in labels)))
        probabilities = np.zeros(self.n_labels, dtype=np.float64)
        for label in selected:
            if label < 0 or label >= self.n_labels:
                raise ValueError("label %d is out of range" % label)
            probabilities[label] = self._model_probability(
                self.models[label], vector
            )
        return probabilities

    def predict_proba_batch(self, X: Iterable[Sequence[float]],
                            labels: Optional[Iterable[int]] = None) -> np.ndarray:
        rows = [self.predict_proba(x, labels=labels) for x in X]
        if not rows:
            return np.zeros((0, self.n_labels), dtype=np.float64)
        return np.vstack(rows)

    def score_gated(self, x: Sequence[float],
                    partition: Sequence[Sequence[int]],
                    gated_clusters: Iterable[int]) -> np.ndarray:
        normalized = normalize_partition(partition, self.n_labels)
        gated = tuple(sorted(set(int(index) for index in gated_clusters)))
        labels = []
        for cluster_index in gated:
            if cluster_index < 0 or cluster_index >= len(normalized):
                raise ValueError("gated cluster index is out of range")
            labels.extend(normalized[cluster_index])
        return self.predict_proba(x, labels=labels)

    def train(self, x: Sequence[float], y: Iterable[int],
              partition: Sequence[Sequence[int]]) -> Dict[str, Any]:
        normalized = normalize_partition(partition, self.n_labels)
        vector = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(vector.size)
        positives = positive_label_mask(y, self.n_labels)
        active_clusters = []
        updated_labels = []
        flat_equivalence = len(normalized) == 1
        for cluster_index, cluster in enumerate(normalized):
            cluster_labels = np.asarray(cluster, dtype=np.int64)
            cluster_active = bool(np.any(positives[cluster_labels]))
            if not flat_equivalence and not cluster_active:
                continue
            if cluster_active:
                active_clusters.append(cluster_index)
            for label in cluster:
                self.models[label].partial_fit(vector, int(positives[label]))
                updated_labels.append(label)
        self.n_training_samples += 1
        self.total_model_updates += len(updated_labels)
        return {
            "active_clusters": tuple(active_clusters),
            "updated_labels": tuple(updated_labels),
            "model_update_count": len(updated_labels),
        }

    partial_fit = train

    @staticmethod
    def _derived_moved_labels(old_partition: Partition,
                              new_partition: Partition) -> Tuple[int, ...]:
        old_membership = {}
        new_membership = {}
        for cluster in old_partition:
            frozen = frozenset(cluster)
            for label in cluster:
                old_membership[label] = frozen
        for cluster in new_partition:
            frozen = frozenset(cluster)
            for label in cluster:
                new_membership[label] = frozen
        return tuple(sorted(
            label for label in old_membership
            if old_membership[label] != new_membership[label]
        ))

    def on_partition_change(
            self, old_partition: Sequence[Sequence[int]],
            new_partition: Sequence[Sequence[int]],
            moved_labels: Optional[Iterable[int]] = None) -> Tuple[int, ...]:
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if moved_labels is None:
            moved = self._derived_moved_labels(
                old_normalized, new_normalized
            )
        else:
            moved = tuple(sorted(set(int(label) for label in moved_labels)))
        for label in moved:
            if label < 0 or label >= self.n_labels:
                raise ValueError("moved label %d is out of range" % label)
            model = self.models[label]
            if hasattr(model, "mark_drift"):
                try:
                    model.mark_drift()
                except Exception as error:
                    self.migration_hook_errors.append({
                        "label": int(label),
                        "source": "model.mark_drift",
                        "error": repr(error),
                    })
            self.migration_counts[label] += 1
            if self.drift_response is not None:
                try:
                    self.drift_response(label, model)
                except Exception as error:
                    self.migration_hook_errors.append({
                        "label": int(label),
                        "source": "drift_response",
                        "error": repr(error),
                    })
        return moved

    def diagnostics(self) -> Dict[str, Any]:
        update_counts = np.asarray(
            [int(getattr(model, "n_updates", 0)) for model in self.models],
            dtype=np.int64,
        )
        positive_counts = np.asarray(
            [int(getattr(model, "positive_updates", 0))
             for model in self.models],
            dtype=np.int64,
        )
        return {
            "n_training_samples": int(self.n_training_samples),
            "total_model_updates": int(self.total_model_updates),
            "per_label_update_counts": update_counts,
            "per_label_positive_counts": positive_counts,
            "migration_counts": self.migration_counts.copy(),
            "migration_hook_errors": tuple(self.migration_hook_errors),
        }


def combine_two_stage_scores(
        stage1_scores: Sequence[float], label_probabilities: Sequence[float],
        partition: Sequence[Sequence[int]], gated_clusters: Iterable[int],
        gamma: float = 1.0) -> np.ndarray:
    """Combine ``s_j ** gamma`` and ``p_l``; ungated labels remain zero."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1]")
    scores = np.asarray(stage1_scores, dtype=np.float64)
    probabilities = np.asarray(label_probabilities, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("stage1_scores must be one-dimensional")
    if probabilities.ndim != 1:
        raise ValueError("label_probabilities must be one-dimensional")
    normalized = normalize_partition(partition, probabilities.size)
    if scores.size != len(normalized):
        raise ValueError("stage1 score count does not match partition")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(probabilities)):
        raise ValueError("scores and probabilities must be finite")

    combined = np.zeros(probabilities.size, dtype=np.float64)
    for cluster_index in sorted(set(int(index) for index in gated_clusters)):
        if cluster_index < 0 or cluster_index >= len(normalized):
            raise ValueError("gated cluster index is out of range")
        factor = 1.0 if gamma == 0.0 else scores[cluster_index] ** gamma
        labels = np.asarray(normalized[cluster_index], dtype=np.int64)
        combined[labels] = factor * probabilities[labels]
    return np.clip(combined, 0.0, 1.0)


@dataclass(frozen=True)
class TwoStagePrediction:
    stage1_scores: np.ndarray
    gate: GateSelection
    label_probabilities: np.ndarray
    combined_scores: np.ndarray


class TwoStageLabelClusterModel:
    """Composition-friendly stage-1/stage-2 online orchestrator."""

    def __init__(
            self, n_labels: int,
            partition: Optional[Sequence[Sequence[int]]] = None,
            n_features: Optional[int] = None,
            gamma: float = 1.0,
            gate_threshold: float = 0.05,
            r_margin: int = 1,
            gate_decay: float = 0.001,
            delta: float = 0.05,
            hard_gate: bool = True,
            stage1: Optional[Stage1MicroClusterPredictor] = None,
            stage2: Optional[OnlineBinaryRelevance] = None,
            stage1_kwargs: Optional[Dict[str, Any]] = None,
            stage2_kwargs: Optional[Dict[str, Any]] = None) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.n_labels = int(n_labels)
        self.n_features = None if n_features is None else int(n_features)
        normalized = (None if partition is None else
                      normalize_partition(partition, self.n_labels))
        if stage1 is None:
            kwargs1 = dict(stage1_kwargs or {})
            stage1 = Stage1MicroClusterPredictor(
                self.n_labels, partition=normalized,
                n_features=self.n_features, **kwargs1
            )
        elif stage1.partition is not None:
            if normalized is None:
                normalized = stage1.partition
            elif normalized != stage1.partition:
                raise ValueError(
                    "injected stage1 partition does not match partition"
                )
        if stage2 is None:
            kwargs2 = dict(stage2_kwargs or {})
            stage2 = OnlineBinaryRelevance(
                self.n_labels, n_features=self.n_features, **kwargs2
            )
        if stage1.n_labels != self.n_labels or stage2.n_labels != self.n_labels:
            raise ValueError("stage components must use the same n_labels")
        self.stage1 = stage1
        self.stage2 = stage2
        self.partition = normalized
        self.gamma = float(gamma)
        self.hard_gate = bool(hard_gate)
        self.gate_tracker = GateWidthTracker(
            threshold=gate_threshold,
            r_margin=r_margin,
            decay_rate=gate_decay,
            delta=delta,
        )

    def _read_partition(self,
                        partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if self.partition is not None and normalized != self.partition:
            raise ValueError(
                "partition differs from model state; call on_partition_change first"
            )
        return normalized

    def _train_partition(self,
                         partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if self.partition is None:
            self.partition = normalized
        elif normalized != self.partition:
            raise ValueError(
                "partition differs from model state; call on_partition_change first"
            )
        return normalized

    def score(self, x: Sequence[float],
              partition: Sequence[Sequence[int]]) -> TwoStagePrediction:
        """Return full score details without updating or lazily decaying state."""
        normalized = self._read_partition(partition)
        transformed = self.stage1.transform_features(x)
        stage1_scores = self.stage1.predict_scores_transformed(
            transformed, normalized
        )
        gate = self.gate_tracker.select(stage1_scores)
        if not self.hard_gate:
            gate = GateSelection(
                gated_clusters=tuple(range(len(normalized))),
                threshold_clusters=gate.threshold_clusters,
                top_r_clusters=gate.top_r_clusters,
                r=gate.r,
                threshold=gate.threshold,
                cardinality_mean=gate.cardinality_mean,
                cardinality_bound=gate.cardinality_bound,
                effective_sample_size=gate.effective_sample_size,
            )
        probabilities = self.stage2.score_gated(
            transformed, normalized, gate.gated_clusters
        )
        combined = combine_two_stage_scores(
            stage1_scores,
            probabilities,
            normalized,
            gate.gated_clusters,
            self.gamma,
        )
        return TwoStagePrediction(
            stage1_scores=stage1_scores,
            gate=gate,
            label_probabilities=probabilities,
            combined_scores=combined,
        )

    def predict_scores(self, x: Sequence[float],
                       partition: Sequence[Sequence[int]]) -> np.ndarray:
        """Return all current combined label scores without mutation."""
        return self.score(x, partition).combined_scores

    def predict_scores_batch(
            self, X: Iterable[Sequence[float]],
            partition: Sequence[Sequence[int]]) -> np.ndarray:
        """Read-only current-state batch scoring for threshold optimization."""
        rows = [self.predict_scores(x, partition) for x in X]
        if not rows:
            return np.zeros((0, self.n_labels), dtype=np.float64)
        return np.vstack(rows)

    # Explicit alias used by integration code to signal that the model state is
    # intentionally frozen during threshold-window rescoring.
    score_current_state_batch = predict_scores_batch

    def predict(self, x: Sequence[float],
                partition: Sequence[Sequence[int]],
                thresholds: Sequence[float]) -> np.ndarray:
        threshold_array = np.asarray(thresholds, dtype=np.float64)
        if threshold_array.ndim == 0:
            threshold_array = np.full(
                self.n_labels, float(threshold_array), dtype=np.float64
            )
        if threshold_array.shape != (self.n_labels,):
            raise ValueError("thresholds must be scalar or length n_labels")
        return (self.predict_scores(x, partition) >= threshold_array).astype(
            np.int32
        )

    def train(self, x: Sequence[float], y: Iterable[int],
              partition: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Train micro-clusters, conditional BR, and gate width in stream order."""
        normalized = self._train_partition(partition)
        transformed = self.stage1.train(x, y, normalized)
        stage2_update = self.stage2.train(transformed, y, normalized)
        active_count = len(stage2_update["active_clusters"])
        r_value = self.gate_tracker.update(
            active_count, len(normalized), self.stage1.n_samples
        )
        return {
            "timestamp": int(self.stage1.n_samples),
            "active_clusters": stage2_update["active_clusters"],
            "updated_labels": stage2_update["updated_labels"],
            "model_update_count": stage2_update["model_update_count"],
            "gate_r": r_value,
        }

    partial_fit = train

    def on_partition_change(
            self, old_partition: Sequence[Sequence[int]],
            new_partition: Sequence[Sequence[int]],
            moved_labels: Optional[Iterable[int]] = None,
            preserve_gate_history: bool = False) -> Tuple[int, ...]:
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if self.partition is not None and old_normalized != self.partition:
            raise ValueError("old_partition does not match model state")
        self.stage1.on_partition_change(
            old_normalized, new_normalized, moved_labels
        )
        self.partition = new_normalized
        if preserve_gate_history:
            self.gate_tracker.on_partition_change(len(new_normalized))
        else:
            self.gate_tracker.reset(len(new_normalized))
        moved = self.stage2.on_partition_change(
            old_normalized, new_normalized, moved_labels
        )
        return moved

    def error_diagnostics(
            self, y: Iterable[int], partition: Sequence[Sequence[int]],
            result: TwoStagePrediction,
            thresholds: Optional[Sequence[float]] = None,
            prediction: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Decompose false negatives into stage-1 and stage-2 misses.

        A true label is a stage-1 miss when its cluster was not gated.  A true
        label inside a gated cluster is a stage-2 miss when the emitted
        decision omits it. ``prediction`` supports non-threshold decisions;
        otherwise the supplied thresholds are applied. Stage-2 attribution is
        omitted when neither decision representation is supplied.
        """
        normalized = self._read_partition(partition)
        positives = positive_label_mask(y, self.n_labels)
        true_labels = tuple(int(label) for label in np.flatnonzero(positives))
        true_clusters = tuple(
            cluster_index
            for cluster_index, cluster in enumerate(normalized)
            if np.any(positives[np.asarray(cluster, dtype=np.int64)])
        )
        gated = set(result.gate.gated_clusters)
        stage1_missed_clusters = tuple(
            cluster for cluster in true_clusters if cluster not in gated
        )
        mapping = label_to_cluster(normalized, self.n_labels)
        stage1_missed_labels = tuple(
            label for label in true_labels
            if int(mapping[label]) not in gated
        )
        false_positive_gates = tuple(
            cluster for cluster in result.gate.gated_clusters
            if cluster not in set(true_clusters)
        )

        if prediction is not None and thresholds is not None:
            raise ValueError("supply prediction or thresholds, not both")
        stage2_missed_labels = ()  # type: Tuple[int, ...]
        if prediction is not None:
            prediction_mask = positive_label_mask(prediction, self.n_labels)
            stage2_missed_labels = tuple(
                label for label in true_labels
                if (int(mapping[label]) in gated and
                    not prediction_mask[label])
            )
        elif thresholds is not None:
            threshold_array = np.asarray(thresholds, dtype=np.float64)
            if threshold_array.ndim == 0:
                threshold_array = np.full(
                    self.n_labels, float(threshold_array), dtype=np.float64
                )
            if threshold_array.shape != (self.n_labels,):
                raise ValueError("thresholds must be scalar or length n_labels")
            stage2_missed_labels = tuple(
                label for label in true_labels
                if (int(mapping[label]) in gated and
                    result.combined_scores[label] < threshold_array[label])
            )
        false_negative_labels = tuple(sorted(
            set(stage1_missed_labels).union(stage2_missed_labels)
        ))

        denominator_labels = max(1, len(true_labels))
        denominator_clusters = max(1, len(true_clusters))
        return {
            "true_labels": true_labels,
            "false_negative_labels": false_negative_labels,
            "true_active_clusters": true_clusters,
            "gated_clusters": result.gate.gated_clusters,
            "false_positive_gated_clusters": false_positive_gates,
            "stage1_missed_clusters": stage1_missed_clusters,
            "stage1_missed_labels": stage1_missed_labels,
            "stage2_missed_labels": stage2_missed_labels,
            "stage2_evaluated": (
                thresholds is not None or prediction is not None
            ),
            "stage1_cluster_miss_rate": (
                len(stage1_missed_clusters) / denominator_clusters),
            "stage1_label_miss_rate": (
                len(stage1_missed_labels) / denominator_labels),
            "stage2_label_miss_rate": (
                len(stage2_missed_labels) / denominator_labels),
        }

    def diagnostics(self) -> Dict[str, Any]:
        n_clusters = 0 if self.partition is None else len(self.partition)
        return {
            "partition": self.partition,
            "gamma": self.gamma,
            "hard_gate": self.hard_gate,
            "stage1": self.stage1.diagnostics(),
            "stage2": self.stage2.diagnostics(),
            "gate": ({} if n_clusters == 0 else
                     self.gate_tracker.diagnostics(n_clusters)),
        }


__all__ = [
    "DecayedMean",
    "GateSelection",
    "GateWidthTracker",
    "MicroCluster",
    "OnlineBinaryRelevance",
    "OnlineFeatureStandardizer",
    "OnlineLogisticRegression",
    "Stage1MicroClusterPredictor",
    "TwoStageLabelClusterModel",
    "TwoStagePrediction",
    "combine_two_stage_scores",
    "label_to_cluster",
    "meta_label_vector",
    "normalize_partition",
    "positive_label_mask",
]
