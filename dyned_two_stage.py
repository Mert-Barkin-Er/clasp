"""Online predictors used by the adaptive label-partition model.

The active ``TwoStageLabelClusterModel`` uses one online logistic activator
per label cluster, then scores only the conditional binary-relevance models
inside the activated clusters. The legacy ``Stage1MicroClusterPredictor``
symbol is retained only so trusted historical pickles can be decoded and
rejected with an explicit architecture error; the active model never
constructs or calls it.

All public prediction methods are read-only. Labels are zero-based.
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


def _safe_scaled_divide(numerator: np.ndarray, denominator: np.ndarray,
                        clip_value: Optional[float]) -> np.ndarray:
    """Divide finite arrays without exposing an intermediate overflow."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        quotient = np.divide(numerator, denominator)
    if np.any(np.isnan(quotient)):
        raise RuntimeError("feature scaling produced an undefined value")
    saturation = (
        np.finfo(np.float64).max
        if clip_value is None else float(clip_value)
    )
    quotient = np.nan_to_num(
        quotient,
        nan=0.0,
        posinf=saturation,
        neginf=-saturation,
    )
    if clip_value is not None:
        quotient = np.clip(quotient, -clip_value, clip_value)
    return quotient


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


class OnlineRMSScaler:
    """Stable, sparse-safe online feature scaling for stage 2.

    Scaling divides each coordinate by its historical root-mean-square value
    without subtracting a mean, so exact zeros remain zeros.  With the default
    zero decay, statistics are cumulative and move increasingly slowly.  A
    finite output clip prevents a newly active rare feature from producing an
    unbounded first gradient.
    """

    def __init__(self, n_features: Optional[int] = None,
                 decay_rate: float = 0.0,
                 scale_floor: float = 0.01,
                 clip_value: Optional[float] = 10.0) -> None:
        if (not np.isfinite(float(decay_rate)) or
                float(decay_rate) < 0.0):
            raise ValueError("decay_rate must be finite and non-negative")
        if (not np.isfinite(float(scale_floor)) or
                float(scale_floor) <= 0.0):
            raise ValueError("scale_floor must be finite and positive")
        if clip_value is not None:
            if (not np.isfinite(float(clip_value)) or
                    float(clip_value) <= 0.0):
                raise ValueError("clip_value must be finite and positive or None")
        self.n_features = (
            None if n_features is None
            else _strict_integer(n_features, "n_features")
        )
        if self.n_features is not None and self.n_features < 0:
            raise ValueError("n_features must be non-negative or None")
        self.decay_rate = float(decay_rate)
        self.scale_floor = float(scale_floor)
        self.clip_value = (
            None if clip_value is None else float(clip_value)
        )
        self.weight = 0.0
        # Per-feature Blue-style scaled sum of squares. This avoids overflow
        # from x*x even when x itself is finite and very large.
        self.feature_scale = None  # type: Optional[np.ndarray]
        self.scaled_sum_sq = None  # type: Optional[np.ndarray]
        self.last_timestamp = None  # type: Optional[int]
        self.n_updates = 0

    def _ensure_dimension(self, x: np.ndarray) -> None:
        if self.n_features is None:
            self.n_features = int(x.size)
        elif x.size != self.n_features:
            raise ValueError("x has %d features; expected %d" % (
                x.size, self.n_features
            ))
        if self.feature_scale is None:
            self.feature_scale = np.zeros(
                self.n_features, dtype=np.float64
            )
            self.scaled_sum_sq = np.zeros(
                self.n_features, dtype=np.float64
            )

    def _decay_factor(self, timestamp: int) -> float:
        factor, _root_factor = self._decay_factors(timestamp)
        return factor

    def _decay_factors(self, timestamp: int) -> Tuple[float, float]:
        if self.last_timestamp is None:
            return 1.0, 1.0
        delta = int(timestamp) - self.last_timestamp
        if delta < 0:
            raise ValueError("timestamps must be non-decreasing")
        # Compute the square-root decay directly. Squaring it may underflow
        # for the weight while the decayed magnitude is still representable.
        root_factor = 2.0 ** (-0.5 * self.decay_rate * delta)
        return root_factor * root_factor, root_factor

    def transform(self, x: Sequence[float]) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        if (self.n_features is None or self.weight <= 0.0 or
                self.feature_scale is None or self.scaled_sum_sq is None):
            transformed = vector.copy()
        else:
            # The normalized value can exceed one after lazy decay because
            # the reference scale shrinks by sqrt(decay) while the matching
            # normalized sum remains unchanged.  Its product with the
            # reference still equals the true weighted RMS.
            normalized_mean_square = np.maximum(
                self.scaled_sum_sq / self.weight, 0.0
            )
            rms = self.feature_scale * np.sqrt(normalized_mean_square)
            effective_scale = np.maximum(rms, self.scale_floor)
            return _safe_scaled_divide(
                vector, effective_scale, self.clip_value
            )
        if self.clip_value is None:
            return transformed
        return np.clip(transformed, -self.clip_value, self.clip_value)

    def update(self, x: Sequence[float], timestamp: int) -> None:
        vector = _as_feature_vector(x, self.n_features)
        self._ensure_dimension(vector)
        numeric_timestamp = _strict_integer(timestamp, "timestamp")
        factor, root_factor = self._decay_factors(numeric_timestamp)
        self.weight *= factor
        # Decay the reference scale instead of the normalized sum.  Both
        # representations are algebraically equivalent, but shrinking the
        # reference lets a later, much smaller observation regain numerical
        # resolution after old extreme values have faded away.
        self.feature_scale *= root_factor

        magnitude = np.abs(vector)
        larger = magnitude > self.feature_scale
        if np.any(larger):
            old_scale = self.feature_scale[larger]
            new_scale = magnitude[larger]
            ratio = np.zeros_like(old_scale)
            nonzero = new_scale > 0.0
            ratio[nonzero] = old_scale[nonzero] / new_scale[nonzero]
            self.scaled_sum_sq[larger] *= ratio * ratio
            self.feature_scale[larger] = new_scale

        scaled = np.zeros_like(vector)
        usable = self.feature_scale > 0.0
        scaled[usable] = vector[usable] / self.feature_scale[usable]
        self.weight += 1.0
        self.scaled_sum_sq += scaled * scaled
        self.last_timestamp = numeric_timestamp
        self.n_updates += 1

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "kind": "rms",
            "decay_rate": float(self.decay_rate),
            "scale_floor": float(self.scale_floor),
            "clip_value": self.clip_value,
            "weight": float(self.weight),
            "last_timestamp": self.last_timestamp,
            "n_updates": int(self.n_updates),
        }


class OnlineSparseRMSScaler(OnlineRMSScaler):
    """RMS scaling with sparse canonicalization for binary coordinates.

    A binary attribute can encode its common/absent category as either zero or
    one.  Ordinary no-centering scaling is sparse-safe only in the first case.
    This scaler freezes each coordinate's first observed binary category as a
    stable zero reference before applying an RMS scale to later mismatches.
    Thus conventional sparse zeros remain zero, while inverted encodings such
    as ``YES=0, NO=1`` are made sparse instead of producing a dense wall of
    ones.  Freezing the reference avoids changing the meaning of already
    learned coefficients when a running category frequency crosses 50%.

    Features stop using modal canonicalization as soon as a non-binary value
    is observed; their raw RMS history has been maintained in parallel, so the
    fallback is immediate and does not require a reset.
    """

    def __init__(self, n_features: Optional[int] = None,
                 decay_rate: float = 0.0,
                 scale_floor: float = 0.01,
                 clip_value: Optional[float] = 10.0) -> None:
        super().__init__(
            n_features=n_features,
            decay_rate=decay_rate,
            scale_floor=scale_floor,
            clip_value=clip_value,
        )
        self.binary_seen = None  # type: Optional[np.ndarray]
        self.binary_reference = None  # type: Optional[np.ndarray]
        self.binary_mismatch_mass = None  # type: Optional[np.ndarray]

    def _ensure_dimension(self, x: np.ndarray) -> None:
        super()._ensure_dimension(x)
        if self.binary_seen is None:
            current_is_binary = (x == 0.0) | (x == 1.0)
            self.binary_seen = current_is_binary.copy()
            self.binary_reference = np.where(
                current_is_binary, x, 0.0
            ).astype(np.float64)
            self.binary_mismatch_mass = np.zeros(
                self.n_features, dtype=np.float64
            )

    def transform(self, x: Sequence[float]) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        transformed = super().transform(vector)
        binary_seen = getattr(self, "binary_seen", None)
        reference = getattr(self, "binary_reference", None)
        mismatch_mass = getattr(self, "binary_mismatch_mass", None)
        if (self.weight <= 0.0 or binary_seen is None or
                reference is None or mismatch_mass is None):
            return transformed

        # A newly non-binary value uses the raw RMS path immediately.  The
        # permanent state transition is materialized only in update(), keeping
        # prediction read-only.
        current_is_binary = (vector == 0.0) | (vector == 1.0)
        modal = binary_seen & current_is_binary
        if not np.any(modal):
            return transformed

        mismatch_probability = np.clip(
            mismatch_mass[modal] / self.weight, 0.0, 1.0
        )
        modal_rms = np.sqrt(mismatch_probability)
        modal_scale = np.maximum(modal_rms, self.scale_floor)
        transformed[modal] = _safe_scaled_divide(
            vector[modal] - reference[modal],
            modal_scale,
            self.clip_value,
        )
        return transformed

    def update(self, x: Sequence[float], timestamp: int) -> None:
        vector = _as_feature_vector(x, self.n_features)
        self._ensure_dimension(vector)
        numeric_timestamp = _strict_integer(timestamp, "timestamp")
        factor = self._decay_factor(numeric_timestamp)
        self.binary_mismatch_mass *= factor
        current_is_binary = (vector == 0.0) | (vector == 1.0)
        self.binary_seen &= current_is_binary
        mismatch = self.binary_seen & (vector != self.binary_reference)
        self.binary_mismatch_mass += mismatch.astype(np.float64)
        super().update(vector, numeric_timestamp)

    def diagnostics(self) -> Dict[str, Any]:
        diagnostic = super().diagnostics()
        diagnostic["kind"] = "sparse_rms"
        binary_seen = getattr(self, "binary_seen", None)
        reference = getattr(self, "binary_reference", None)
        if binary_seen is None:
            binary_count = 0
            inverted_count = 0
        else:
            binary_count = int(np.count_nonzero(binary_seen))
            inverted_count = (
                0 if reference is None
                else int(np.count_nonzero(
                    binary_seen & (reference == 1.0)
                ))
            )
        diagnostic.update({
            "binary_feature_count": binary_count,
            "inverted_binary_feature_count": inverted_count,
        })
        return diagnostic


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


class OnlineClusterActivation:
    """Online logistic meta-label models for the current label partition.

    Each label cluster has one binary activator trained on every stream row.
    Its target is one exactly when any label in that cluster is positive.
    Feature preprocessing is shared across activators and is independent from
    the conditional label learners.
    """

    def __init__(
            self, n_labels: int,
            partition: Optional[Sequence[Sequence[int]]] = None,
            n_features: Optional[int] = None,
            learning_rate: float = 0.05,
            l2: float = 0.0,
            preprocessing: str = "sparse_rms",
            scaler_decay: float = 0.0,
            scaler_clip: Optional[float] = 10.0,
            scaler_floor: float = 0.01) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        if preprocessing not in {"none", "rms", "sparse_rms"}:
            raise ValueError(
                "preprocessing must be 'none', 'rms', or 'sparse_rms'"
            )
        self.n_labels = int(n_labels)
        self.n_features = (
            None if n_features is None
            else _strict_integer(n_features, "n_features")
        )
        if self.n_features is not None and self.n_features < 0:
            raise ValueError("n_features must be non-negative or None")
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        # Validate learner hyperparameters before building any state.
        OnlineLogisticRegression(
            n_features=self.n_features,
            learning_rate=self.learning_rate,
            l2=self.l2,
        )
        self.preprocessing = str(preprocessing)
        scaler_class = (
            OnlineSparseRMSScaler
            if self.preprocessing == "sparse_rms"
            else OnlineRMSScaler
        )
        self.feature_scaler = (
            scaler_class(
                n_features=self.n_features,
                decay_rate=scaler_decay,
                scale_floor=scaler_floor,
                clip_value=scaler_clip,
            )
            if self.preprocessing != "none" else None
        )
        self.partition = normalize_partition(
            (
                (tuple(range(self.n_labels)),)
                if partition is None else partition
            ),
            self.n_labels,
        )
        self.models = [self._new_model() for _cluster in self.partition]
        self.n_training_samples = 0
        self.total_model_updates = 0
        self.partition_changes = 0
        self.carried_model_count = 0
        self.reset_model_count = 0

    def _new_model(self) -> OnlineLogisticRegression:
        return OnlineLogisticRegression(
            n_features=self.n_features,
            learning_rate=self.learning_rate,
            l2=self.l2,
        )

    def _validated_partition(
            self, partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if normalized != self.partition:
            raise ValueError(
                "partition differs from activation state; "
                "call on_partition_change first"
            )
        return normalized

    def transform_features(self, x: Sequence[float]) -> np.ndarray:
        vector = _as_feature_vector(x, self.n_features)
        if self.feature_scaler is None:
            return vector.copy()
        return self.feature_scaler.transform(vector)

    @staticmethod
    def _probability(model: Any, x: np.ndarray) -> float:
        value = np.asarray(model.predict_proba(x), dtype=np.float64)
        if value.ndim == 0:
            probability = float(value)
        else:
            flat = value.ravel()
            if flat.size == 0:
                raise ValueError("activation model returned an empty probability")
            probability = float(flat[-1])
        if not np.isfinite(probability):
            raise ValueError("activation model returned a non-finite probability")
        return float(np.clip(probability, 0.0, 1.0))

    def predict_scores(
            self, x: Sequence[float],
            partition: Sequence[Sequence[int]]) -> np.ndarray:
        """Return read-only cluster-activation probabilities."""
        normalized = self._validated_partition(partition)
        if len(normalized) == 1:
            # The flat partition is the exact full-BR anchor.
            _as_feature_vector(x, self.n_features)
            return np.ones(1, dtype=np.float64)
        vector = self.transform_features(x)
        return np.asarray(
            [self._probability(model, vector) for model in self.models],
            dtype=np.float64,
        )

    def train(
            self, x: Sequence[float], y: Iterable[int],
            partition: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Train every cluster activator on the revealed meta-label vector."""
        normalized = self._validated_partition(partition)
        raw = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(raw.size)
        vector = self.transform_features(raw)
        targets = meta_label_vector(y, normalized, self.n_labels)
        for model, target in zip(self.models, targets):
            model.partial_fit(vector, int(target))
        timestamp = self.n_training_samples + 1
        if self.feature_scaler is not None:
            self.feature_scaler.update(raw, timestamp)
        self.n_training_samples = timestamp
        self.total_model_updates += len(self.models)
        return {
            "timestamp": int(timestamp),
            "active_clusters": tuple(
                int(index) for index in np.flatnonzero(targets)
            ),
            "targets": targets,
            "updated_clusters": tuple(range(len(self.models))),
            "model_update_count": len(self.models),
        }

    partial_fit = train

    def on_partition_change(
            self, old_partition: Sequence[Sequence[int]],
            new_partition: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Carry exact cluster models and reset activators whose target changed."""
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if old_normalized != self.partition:
            raise ValueError("old_partition does not match activation state")
        old_models = {
            cluster: model
            for cluster, model in zip(old_normalized, self.models)
        }
        new_models = []
        carried = []
        reset = []
        for index, cluster in enumerate(new_normalized):
            model = old_models.get(cluster)
            if model is None:
                model = self._new_model()
                reset.append(index)
            else:
                carried.append(index)
            new_models.append(model)
        self.partition = new_normalized
        self.models = new_models
        self.partition_changes += 1
        self.carried_model_count += len(carried)
        self.reset_model_count += len(reset)
        return {
            "carried_clusters": tuple(carried),
            "reset_clusters": tuple(reset),
        }

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "kind": "online_logistic_cluster_activation",
            "partition": self.partition,
            "n_training_samples": int(self.n_training_samples),
            "total_model_updates": int(self.total_model_updates),
            "partition_changes": int(self.partition_changes),
            "carried_model_count": int(self.carried_model_count),
            "reset_model_count": int(self.reset_model_count),
            "per_cluster_update_counts": np.asarray(
                [int(getattr(model, "n_updates", 0))
                 for model in self.models],
                dtype=np.int64,
            ),
            "per_cluster_positive_counts": np.asarray(
                [int(getattr(model, "positive_updates", 0))
                 for model in self.models],
                dtype=np.int64,
            ),
            "preprocessing": self.preprocessing,
            "feature_scaler": (
                None
                if self.feature_scaler is None
                else self.feature_scaler.diagnostics()
            ),
        }


class OnlineBinaryRelevance:
    """Portable per-label online models with optional conditional training."""

    def __init__(self, n_labels: int, n_features: Optional[int] = None,
                 learning_rate: float = 0.05, l2: float = 0.0,
                 model_factory: Optional[Callable[[int], Any]] = None,
                 drift_response: Optional[Callable[[int, Any], None]] = None,
                 drift_learning_rate_boost: float = 2.0,
                 drift_adaptation_updates: int = 20,
                 preprocessing: str = "none",
                 scaler_decay: float = 0.0,
                 scaler_clip: Optional[float] = 10.0,
                 scaler_floor: float = 0.01,
                 conditional_training: bool = True) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        if preprocessing not in {"none", "rms", "sparse_rms"}:
            raise ValueError(
                "preprocessing must be 'none', 'rms', or 'sparse_rms'"
            )
        self.n_labels = int(n_labels)
        self.n_features = (
            None if n_features is None
            else _strict_integer(n_features, "n_features")
        )
        if self.n_features is not None and self.n_features < 0:
            raise ValueError("n_features must be non-negative or None")
        self.conditional_training = bool(conditional_training)
        self.preprocessing = str(preprocessing)
        scaler_class = (
            OnlineSparseRMSScaler
            if self.preprocessing == "sparse_rms"
            else OnlineRMSScaler
        )
        self.feature_scaler = (
            scaler_class(
                n_features=self.n_features,
                decay_rate=scaler_decay,
                scale_floor=scaler_floor,
                clip_value=scaler_clip,
            )
            if self.preprocessing != "none" else None
        )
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

    def transform_features(self, x: Sequence[float]) -> np.ndarray:
        """Return the read-only stage-2 feature representation."""
        vector = _as_feature_vector(x, self.n_features)
        preprocessing = getattr(self, "preprocessing", "none")
        if preprocessing == "none":
            return vector.copy()
        scaler = getattr(self, "feature_scaler", None)
        if scaler is None:
            raise RuntimeError("stage-2 RMS preprocessing has no scaler")
        return scaler.transform(vector)

    def predict_proba(self, x: Sequence[float],
                      labels: Optional[Iterable[int]] = None) -> np.ndarray:
        """Score all labels, or only ``labels`` (others are returned as zero)."""
        vector = self.transform_features(x)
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
        raw = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(raw.size)
        vector = self.transform_features(raw)
        positives = positive_label_mask(y, self.n_labels)
        active_clusters = []
        updated_labels = []
        for cluster_index, cluster in enumerate(normalized):
            cluster_labels = np.asarray(cluster, dtype=np.int64)
            cluster_active = bool(np.any(positives[cluster_labels]))
            if (self.conditional_training and len(normalized) > 1 and
                    not cluster_active):
                continue
            if cluster_active:
                active_clusters.append(cluster_index)
            for label in cluster:
                self.models[label].partial_fit(vector, int(positives[label]))
                updated_labels.append(label)
        next_timestamp = self.n_training_samples + 1
        scaler = getattr(self, "feature_scaler", None)
        if scaler is not None:
            scaler.update(raw, next_timestamp)
        self.n_training_samples = next_timestamp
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
            "conditional_training": bool(
                getattr(self, "conditional_training", True)
            ),
            "preprocessing": getattr(self, "preprocessing", "none"),
            "feature_scaler": (
                None
                if getattr(self, "feature_scaler", None) is None
                else self.feature_scaler.diagnostics()
            ),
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

    @property
    def activation_scores(self) -> np.ndarray:
        """Semantic alias for the legacy ``stage1_scores`` field name."""
        return self.stage1_scores


class TwoStageLabelClusterModel:
    """Activate label clusters, then score only their conditional BR models.

    Label partitions are supplied by the independent label-clustering layer.
    This model never creates or queries feature micro-clusters: one online
    logistic meta-label learner estimates whether each current label cluster
    is active, and the gate limits binary-relevance scoring to those clusters.
    """

    def __init__(
            self, n_labels: int,
            partition: Optional[Sequence[Sequence[int]]] = None,
            n_features: Optional[int] = None,
            gamma: float = 1.0,
            gate_threshold: float = 0.05,
            r_margin: int = 1,
            gate_decay: float = 0.001,
            delta: float = 0.05,
            activation: Optional[OnlineClusterActivation] = None,
            stage2: Optional[OnlineBinaryRelevance] = None,
            activation_kwargs: Optional[Dict[str, Any]] = None,
            stage2_kwargs: Optional[Dict[str, Any]] = None) -> None:
        n_labels = _strict_integer(n_labels, "n_labels")
        if n_labels < 1:
            raise ValueError("n_labels must be positive")
        if not 0.0 <= float(gamma) <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.n_labels = int(n_labels)
        self.n_features = (
            None if n_features is None
            else _strict_integer(n_features, "n_features")
        )
        if self.n_features is not None and self.n_features < 0:
            raise ValueError("n_features must be non-negative or None")
        normalized = normalize_partition(
            (
                (tuple(range(self.n_labels)),)
                if partition is None else partition
            ),
            self.n_labels,
        )
        if activation is None:
            activation = OnlineClusterActivation(
                self.n_labels,
                partition=normalized,
                n_features=self.n_features,
                **dict(activation_kwargs or {}),
            )
        if activation.n_labels != self.n_labels:
            raise ValueError("activation must use the same n_labels")
        if activation.partition != normalized:
            raise ValueError("activation must use the current partition")
        if stage2 is None:
            kwargs2 = dict(stage2_kwargs or {})
            kwargs2["conditional_training"] = True
            stage2 = OnlineBinaryRelevance(
                self.n_labels, n_features=self.n_features, **kwargs2
            )
        if stage2.n_labels != self.n_labels:
            raise ValueError("stage2 must use the same n_labels")
        if not getattr(stage2, "conditional_training", True):
            raise ValueError(
                "stage2 must use conditional training for selective "
                "label-cluster activation"
            )
        self.activation = activation
        self.stage1 = activation
        self.stage2 = stage2
        self.partition = normalized
        self.gamma = float(gamma)
        self.gate_tracker = GateWidthTracker(
            threshold=gate_threshold,
            r_margin=r_margin,
            decay_rate=gate_decay,
            delta=delta,
        )
        self.stage2_input_source = "raw"
        self.last_activation_partition_change = None

    def _read_partition(self,
                        partition: Sequence[Sequence[int]]) -> Partition:
        normalized = normalize_partition(partition, self.n_labels)
        if normalized != self.partition:
            raise ValueError(
                "partition differs from model state; call on_partition_change first"
            )
        return normalized

    def score(self, x: Sequence[float],
              partition: Sequence[Sequence[int]]) -> TwoStagePrediction:
        """Activate clusters and score only labels inside the selected gate."""
        normalized = self._read_partition(partition)
        raw = _as_feature_vector(x, self.n_features)
        activation_scores = self.activation.predict_scores(raw, normalized)
        gate = self.gate_tracker.select(activation_scores)
        probabilities = self.stage2.score_gated(
            raw, normalized, gate.gated_clusters
        )
        combined = combine_two_stage_scores(
            activation_scores,
            probabilities,
            normalized,
            gate.gated_clusters,
            gamma=self.gamma,
        )
        return TwoStagePrediction(
            stage1_scores=activation_scores,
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
        result = self.score(x, partition)
        prediction = result.combined_scores >= threshold_array
        # A zero threshold must not turn deliberately unscored labels positive.
        eligible = np.zeros(self.n_labels, dtype=bool)
        normalized = self._read_partition(partition)
        for cluster_index in result.gate.gated_clusters:
            labels = np.asarray(
                normalized[cluster_index], dtype=np.int64
            )
            eligible[labels] = True
        return np.logical_and(prediction, eligible).astype(np.int32)

    def train(self, x: Sequence[float], y: Iterable[int],
              partition: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Train all activators and BR learners in true-active clusters."""
        normalized = self._read_partition(partition)
        # Normalize once so one-shot iterables cannot be consumed by the
        # activation layer before the conditional BR layer sees them.
        labels = positive_label_mask(y, self.n_labels)
        activation_update = self.activation.train(x, labels, normalized)
        stage2_update = self.stage2.train(x, labels, normalized)
        active_clusters = activation_update["active_clusters"]
        gate_r = self.gate_tracker.update(
            len(active_clusters),
            len(normalized),
            activation_update["timestamp"],
        )
        return {
            "timestamp": int(activation_update["timestamp"]),
            "active_clusters": active_clusters,
            "activation_targets": activation_update["targets"],
            "updated_activation_clusters": (
                activation_update["updated_clusters"]
            ),
            "updated_labels": stage2_update["updated_labels"],
            "model_update_count": stage2_update["model_update_count"],
            "activation_model_update_count": (
                activation_update["model_update_count"]
            ),
            "gate_r": gate_r,
        }

    partial_fit = train

    def on_partition_change(
            self, old_partition: Sequence[Sequence[int]],
            new_partition: Sequence[Sequence[int]],
            moved_labels: Optional[Iterable[int]] = None,
            preserve_gate_history: bool = False) -> Tuple[int, ...]:
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if old_normalized != self.partition:
            raise ValueError("old_partition does not match model state")
        if moved_labels is not None:
            moved_labels = tuple(sorted(set(
                _strict_integer(label, "moved label")
                for label in moved_labels
            )))
            for label in moved_labels:
                if label < 0 or label >= self.n_labels:
                    raise ValueError(
                        "moved label %d is out of range" % label
                    )
        activation_change = self.activation.on_partition_change(
            old_normalized, new_normalized
        )
        moved = self.stage2.on_partition_change(
            old_normalized, new_normalized, moved_labels
        )
        self.partition = new_normalized
        if preserve_gate_history:
            self.gate_tracker.on_partition_change(len(new_normalized))
        else:
            self.gate_tracker.reset(len(new_normalized))
        self.last_activation_partition_change = activation_change
        return moved

    def error_diagnostics(
            self, y: Iterable[int], partition: Sequence[Sequence[int]],
            result: TwoStagePrediction,
            thresholds: Optional[Sequence[float]] = None,
            prediction: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Decompose false negatives into activation and BR decision misses."""
        normalized = self._read_partition(partition)
        positives = positive_label_mask(y, self.n_labels)
        true_labels = tuple(int(label) for label in np.flatnonzero(positives))
        true_clusters = tuple(
            cluster_index
            for cluster_index, cluster in enumerate(normalized)
            if np.any(positives[np.asarray(cluster, dtype=np.int64)])
        )
        activated_clusters = tuple(result.gate.gated_clusters)
        activated_set = set(activated_clusters)
        true_cluster_set = set(true_clusters)
        activation_missed_clusters = tuple(
            index for index in true_clusters if index not in activated_set
        )
        false_positive_activated_clusters = tuple(
            index for index in activated_clusters
            if index not in true_cluster_set
        )
        membership = label_to_cluster(normalized, self.n_labels)
        activation_missed_labels = tuple(
            label for label in true_labels
            if int(membership[label]) not in activated_set
        )
        scored_labels = tuple(
            label
            for cluster_index in activated_clusters
            for label in normalized[cluster_index]
        )

        if prediction is not None and thresholds is not None:
            raise ValueError("supply prediction or thresholds, not both")
        br_missed_labels = ()  # type: Tuple[int, ...]
        if prediction is not None:
            prediction_mask = positive_label_mask(prediction, self.n_labels)
            br_missed_labels = tuple(
                label for label in true_labels
                if (
                    int(membership[label]) in activated_set
                    and not prediction_mask[label]
                )
            )
        elif thresholds is not None:
            threshold_array = np.asarray(thresholds, dtype=np.float64)
            if threshold_array.ndim == 0:
                threshold_array = np.full(
                    self.n_labels, float(threshold_array), dtype=np.float64
                )
            if threshold_array.shape != (self.n_labels,):
                raise ValueError("thresholds must be scalar or length n_labels")
            br_missed_labels = tuple(
                label for label in true_labels
                if (
                    int(membership[label]) in activated_set
                    and result.combined_scores[label] <
                    threshold_array[label]
                )
            )

        false_negative_labels = tuple(sorted(
            set(activation_missed_labels).union(br_missed_labels)
        ))
        denominator_labels = max(1, len(true_labels))
        denominator_clusters = max(1, len(true_clusters))
        return {
            "true_labels": true_labels,
            "false_negative_labels": false_negative_labels,
            "true_active_clusters": true_clusters,
            "activated_clusters": activated_clusters,
            "scored_labels": scored_labels,
            "activation_missed_clusters": activation_missed_clusters,
            "activation_missed_labels": activation_missed_labels,
            "br_missed_labels": br_missed_labels,
            "false_positive_activated_clusters": (
                false_positive_activated_clusters
            ),
            "decision_evaluated": (
                thresholds is not None or prediction is not None
            ),
            "activation_cluster_miss_rate": (
                len(activation_missed_clusters) / denominator_clusters
            ),
            "activation_label_miss_rate": (
                len(activation_missed_labels) / denominator_labels
            ),
            "br_label_miss_rate": (
                len(br_missed_labels) / denominator_labels
            ),
            "missed_labels": false_negative_labels,
            "label_miss_rate": (
                len(false_negative_labels) / denominator_labels
            ),
        }

    def diagnostics(self) -> Dict[str, Any]:
        n_clusters = len(self.partition)
        activation_diagnostics = self.activation.diagnostics()
        return {
            "partition": self.partition,
            "feature_microclusters_enabled": False,
            "stage2_input_source": "raw",
            "gamma": self.gamma,
            "activation": activation_diagnostics,
            "stage1": activation_diagnostics,
            "stage2": self.stage2.diagnostics(),
            "gate": self.gate_tracker.diagnostics(n_clusters),
            "last_activation_partition_change": (
                self.last_activation_partition_change
            ),
        }


__all__ = [
    "DecayedMean",
    "GateSelection",
    "GateWidthTracker",
    "OnlineBinaryRelevance",
    "OnlineClusterActivation",
    "OnlineFeatureStandardizer",
    "OnlineLogisticRegression",
    "OnlineRMSScaler",
    "OnlineSparseRMSScaler",
    "TwoStageLabelClusterModel",
    "TwoStagePrediction",
    "combine_two_stage_scores",
    "label_to_cluster",
    "meta_label_vector",
    "normalize_partition",
    "positive_label_mask",
]
