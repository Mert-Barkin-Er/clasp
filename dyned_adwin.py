"""Compatibility wrapper for ADWIN drift detectors.

River is the preferred backend.  The legacy scikit-multiflow implementation
is used only when River is unavailable.  Imports are deliberately lazy so the
rest of ML-DynED can still be imported in environments without either
optional dependency.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Dict


DEFAULT_DELTA = 0.002
DEFAULT_CLOCK = 32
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
        self._backend, self._detector = self._build_detector()
        self._drift_detected = False

    def _build_detector(self):
        river_error = None
        try:
            river_drift = importlib.import_module("river.drift")
            river_adwin = river_drift.ADWIN
            detector = river_adwin(delta=self.delta, clock=self.clock)
            return "river", detector
        except _BACKEND_INITIALIZATION_ERRORS as error:
            # Optional native extensions can fail even when the package is
            # installed, for example when River was compiled against a
            # different NumPy ABI.  Treat the complete setup as one backend
            # probe and let the supported fallback have a chance to start.
            river_error = error

        try:
            multiflow_drift = importlib.import_module(
                "skmultiflow.drift_detection"
            )
            multiflow_adwin = multiflow_drift.ADWIN
            detector = multiflow_adwin(delta=self.delta)
            set_clock = getattr(detector, "set_clock", None)
            if not callable(set_clock):
                raise RuntimeError(
                    "the ADWIN implementation does not support set_clock"
                )
            set_clock(self.clock)
            return "scikit-multiflow", detector
        except _BACKEND_INITIALIZATION_ERRORS as multiflow_error:
            river_failure = self._backend_failure("River", river_error)
            multiflow_failure = self._backend_failure(
                "scikit-multiflow", multiflow_error
            )
            raise ImportError(
                "ADWIN could not initialize either supported backend. "
                f"{river_failure}; {multiflow_failure}. Please install or "
                "reinstall "
                "a compatible 'river' package (preferred), or install "
                "scikit-multiflow. A NumPy binary-incompatibility message "
                "means the compiled backend and NumPy must be reinstalled "
                "for the same Python environment."
            ) from multiflow_error

    @staticmethod
    def _backend_failure(name: str, error: Exception) -> str:
        return f"{name} failed with {type(error).__name__}: {error}"

    @property
    def backend(self) -> str:
        """Name of the selected implementation."""
        return self._backend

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
        if self.backend == "river":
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
            "delta": self.delta,
            "clock": self.clock,
            "width": self.width,
            "estimation": self.estimation,
            "drift_detected": self.drift_detected,
        }


__all__ = [
    "ADWINDetector",
    "DEFAULT_CLOCK",
    "DEFAULT_DELTA",
]
