"""Compatibility wrapper for ADWIN drift detectors.

River is the preferred backend.  The legacy scikit-multiflow implementation
is tried next. A bundled pure-Python ADWIN2 implementation is the final
fallback, so drift detection remains available even when optional compiled
extensions cannot load.
"""

from __future__ import annotations

import importlib
import math
import os
from collections import deque
from typing import Any, Dict


DEFAULT_DELTA = 0.002
DEFAULT_CLOCK = 32
ADWIN_IMPLEMENTATION_VERSION = "adwin2-fallback-v1"
ADWIN_SOURCE_PATH = os.path.abspath(__file__)
_BACKEND_INITIALIZATION_ERRORS = (
    ImportError,
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    SystemError,
)


def _validated_delta(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("delta must be a finite number strictly between 0 and 1")
    try:
        delta = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "delta must be a finite number strictly between 0 and 1"
        ) from error
    if not math.isfinite(delta) or not 0.0 < delta < 1.0:
        raise ValueError("delta must be a finite number strictly between 0 and 1")
    return delta


def _validated_clock(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("clock must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("clock must be a positive integer") from error
    if (
        not math.isfinite(numeric)
        or not numeric.is_integer()
        or numeric < 1.0
    ):
        raise ValueError("clock must be a positive integer")
    return int(numeric)


def _validated_observation(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    try:
        observation = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("ADWIN observations must be finite numbers") from error
    if not math.isfinite(observation):
        raise ValueError("ADWIN observations must be finite numbers")
    return observation


class _PurePythonADWIN:
    """Dependency-free ADWIN2 using exponentially compressed buckets.

    This is a direct Python implementation of the same bucket compression and
    variance-aware cut test used by River's ADWIN defaults. Memory is
    logarithmic in the retained adaptive-window width.
    """

    def __init__(
        self,
        delta=DEFAULT_DELTA,
        clock=DEFAULT_CLOCK,
        max_buckets=5,
        min_window_length=5,
        grace_period=10,
    ):
        self.delta = float(delta)
        self.clock = int(clock)
        self.max_buckets = int(max_buckets)
        self.min_window_length = int(min_window_length)
        self.grace_period = int(grace_period)
        self._reset()

    def _reset(self):
        self._rows = [deque()]
        self.width = 0
        self.total = 0.0
        self.variance = 0.0
        self.tick = 0
        self.n_detections = 0
        self.drift_detected = False

    @property
    def estimation(self):
        return self.total / self.width if self.width else 0.0

    @property
    def bucket_count(self):
        return sum(len(row) for row in self._rows)

    def update(self, value):
        if self.drift_detected:
            self._reset()
        self._insert_element(float(value))
        self.drift_detected = self._detect_change()
        return self

    def acknowledge_change(self):
        self.drift_detected = False

    def _insert_element(self, value):
        self._rows[0].append((value, 0.0))
        old_width = self.width
        self.width += 1
        if old_width:
            old_mean = self.total / old_width
            self.variance += (
                old_width * (value - old_mean) * (value - old_mean)
                / self.width
            )
        self.total += value
        self._compress_buckets()

    def _compress_buckets(self):
        level = 0
        while level < len(self._rows):
            row = self._rows[level]
            if len(row) != self.max_buckets + 1:
                break
            total_left, variance_left = row.popleft()
            total_right, variance_right = row.popleft()
            bucket_size = float(1 << level)
            mean_left = total_left / bucket_size
            mean_right = total_right / bucket_size
            merged_variance = (
                variance_left
                + variance_right
                + 0.5 * bucket_size * (mean_left - mean_right) ** 2
            )
            if level + 1 == len(self._rows):
                self._rows.append(deque())
            next_row = self._rows[level + 1]
            next_row.append((total_left + total_right, merged_variance))
            if len(next_row) <= self.max_buckets:
                break
            level += 1

    def _delete_oldest_bucket(self):
        while self._rows and not self._rows[-1]:
            self._rows.pop()
        level = len(self._rows) - 1
        bucket_total, bucket_variance = self._rows[level].popleft()
        bucket_width = 1 << level
        remaining_width = self.width - bucket_width
        if remaining_width <= 0:
            self._reset()
            return bucket_width

        bucket_mean = bucket_total / bucket_width
        remaining_total = self.total - bucket_total
        remaining_mean = remaining_total / remaining_width
        removed_variance = (
            bucket_variance
            + bucket_width
            * remaining_width
            * (bucket_mean - remaining_mean) ** 2
            / self.width
        )
        self.width = remaining_width
        self.total = remaining_total
        self.variance = max(0.0, self.variance - removed_variance)
        if not self._rows[level] and level == len(self._rows) - 1 and level:
            self._rows.pop()
        return bucket_width

    def _detect_change(self):
        self.tick += 1
        if self.tick % self.clock or self.width <= self.grace_period:
            return False

        change_detected = False
        reduce_width = True
        while reduce_width:
            reduce_width = False
            older_width = 0.0
            newer_width = float(self.width)
            older_total = 0.0
            newer_total = self.total
            stop = False

            for level in range(len(self._rows) - 1, -1, -1):
                bucket_width = float(1 << level)
                row = self._rows[level]
                for position, (bucket_total, _bucket_variance) in enumerate(row):
                    older_width += bucket_width
                    newer_width -= bucket_width
                    older_total += bucket_total
                    newer_total -= bucket_total

                    if level == 0 and position == len(row) - 1:
                        stop = True
                        break
                    if (
                        older_width >= self.min_window_length
                        and newer_width >= self.min_window_length
                    ):
                        mean_difference = (
                            older_total / older_width
                            - newer_total / newer_width
                        )
                        if self._evaluate_cut(
                            older_width, newer_width, mean_difference
                        ):
                            self._delete_oldest_bucket()
                            reduce_width = True
                            change_detected = True
                            stop = True
                            break
                if stop:
                    break

        if change_detected:
            self.n_detections += 1
        return change_detected

    def _evaluate_cut(self, older_width, newer_width, mean_difference):
        adjusted_delta = math.log(
            2.0 * math.log(float(self.width)) / self.delta
        )
        reciprocal_m = (
            1.0
            / (older_width - self.min_window_length + 1.0)
            + 1.0
            / (newer_width - self.min_window_length + 1.0)
        )
        epsilon = (
            math.sqrt(
                2.0
                * reciprocal_m
                * (self.variance / self.width)
                * adjusted_delta
            )
            + (2.0 / 3.0) * adjusted_delta * reciprocal_m
        )
        return abs(mean_difference) > epsilon


class ADWINDetector:
    """Expose one stable interface over River and scikit-multiflow ADWIN.

    Parameters
    ----------
    delta:
        ADWIN's significance level.  It must lie strictly between zero and
        one.
    clock:
        Number of observations between change checks.  River accepts this in
        the constructor; scikit-multiflow exposes it through ``set_clock``.

    Notes
    -----
    ``update`` returns the alarm for the observation just supplied.  This is
    intentionally different from River's ``update`` return value (``None``)
    and gives callers the same workflow for either backend.
    """

    def __init__(self, delta: float = DEFAULT_DELTA,
                 clock: int = DEFAULT_CLOCK) -> None:
        self.delta = _validated_delta(delta)
        self.clock = _validated_clock(clock)
        self._backend_failures = []
        self._backend, self._detector = self._build_detector()
        self._drift_detected = False

    def _build_detector(self):
        try:
            river_drift = importlib.import_module("river.drift")
            river_adwin = river_drift.ADWIN
            probe = river_adwin(delta=self.delta, clock=self.clock)
            probe.update(0.0)
            bool(probe.drift_detected)
            float(probe.width)
            float(probe.estimation)
            detector = river_adwin(delta=self.delta, clock=self.clock)
            return "river", detector
        except _BACKEND_INITIALIZATION_ERRORS as error:
            self._backend_failures.append(
                self._backend_failure("River", error)
            )

        try:
            multiflow_drift = importlib.import_module(
                "skmultiflow.drift_detection"
            )
            multiflow_adwin = multiflow_drift.ADWIN
            probe = self._new_multiflow_detector(multiflow_adwin)
            probe.add_element(0.0)
            bool(probe.detected_change())
            float(probe.width)
            float(probe.estimation)
            detector = self._new_multiflow_detector(multiflow_adwin)
            return "scikit-multiflow", detector
        except _BACKEND_INITIALIZATION_ERRORS as multiflow_error:
            self._backend_failures.append(
                self._backend_failure(
                    "scikit-multiflow", multiflow_error
                )
            )

        return "pure-python", _PurePythonADWIN(
            delta=self.delta, clock=self.clock
        )

    def _new_multiflow_detector(self, detector_type):
        detector = detector_type(delta=self.delta)
        set_clock = getattr(detector, "set_clock", None)
        if not callable(set_clock):
            raise RuntimeError(
                "the ADWIN implementation does not support set_clock"
            )
        set_clock(self.clock)
        return detector

    @staticmethod
    def _backend_failure(name: str, error: Exception) -> str:
        return f"{name} failed with {type(error).__name__}: {error}"

    @property
    def backend(self) -> str:
        """Name of the selected implementation."""
        return self._backend

    @property
    def backend_failures(self):
        """Initialization failures from higher-priority optional backends."""
        return tuple(self._backend_failures)

    @property
    def drift_detected(self) -> bool:
        """Whether the most recent observation raised an alarm."""
        return self._drift_detected

    @property
    def width(self) -> float:
        """Current adaptive-window width reported by the backend."""
        width = getattr(self._detector, "width", None)
        if width is None:
            raise RuntimeError(
                "The installed ADWIN backend does not expose window width"
            )
        return float(width or 0.0)

    @property
    def estimation(self) -> float:
        """Current adaptive-window mean reported by the backend."""
        return float(getattr(self._detector, "estimation", 0.0) or 0.0)

    def update(self, value: float) -> bool:
        """Consume one numeric observation and return its drift alarm."""
        observation = _validated_observation(value)
        if self.backend in {"river", "pure-python"}:
            self._detector.update(observation)
            detected = bool(self._detector.drift_detected)
        else:
            self._detector.add_element(observation)
            detected = bool(self._detector.detected_change())
        self._drift_detected = detected
        return detected

    def fresh(self) -> "ADWINDetector":
        """Return an empty detector with the same ADWIN parameters."""
        return type(self)(delta=self.delta, clock=self.clock)

    def acknowledge_change(self) -> None:
        """Clear the alarm while retaining ADWIN's post-cut window.

        River otherwise resets its complete helper state on the update after
        an alarm.  This hook is used when a two-sided statistical change was
        an error decrease: the classifier is kept, so the retained improved
        window is the appropriate baseline for the next comparison.
        """

        self._drift_detected = False
        if self.backend == "pure-python":
            self._detector.acknowledge_change()
            return
        if self.backend == "river":
            if hasattr(self._detector, "_drift_detected"):
                self._detector._drift_detected = False
            else:
                try:
                    self._detector.drift_detected = False
                except (AttributeError, TypeError):
                    pass
            return
        reset_change = getattr(self._detector, "reset_change", None)
        if callable(reset_change):
            reset_change()

    def diagnostics(self) -> Dict[str, Any]:
        """Return compact, serialization-friendly detector state."""
        return {
            "backend": self.backend,
            "backend_failures": list(self.backend_failures),
            "delta": self.delta,
            "clock": self.clock,
            "width": self.width,
            "estimation": self.estimation,
            "drift_detected": self.drift_detected,
        }


__all__ = [
    "ADWIN_IMPLEMENTATION_VERSION",
    "ADWIN_SOURCE_PATH",
    "ADWINDetector",
    "DEFAULT_CLOCK",
    "DEFAULT_DELTA",
]
