"""Thin adapter around River's ADWIN drift detector."""

from __future__ import annotations

import math
import os
from typing import Any, Dict

from river.drift import ADWIN as RiverADWIN


DEFAULT_DELTA = 0.002
DEFAULT_CLOCK = 32
ADWIN_IMPLEMENTATION_VERSION = "river"
ADWIN_SOURCE_PATH = os.path.abspath(__file__)


def _validated_delta(value: Any) -> float:
    delta = float(value)
    if isinstance(value, bool) or not math.isfinite(delta) or not 0.0 < delta < 1.0:
        raise ValueError("delta must be a finite number strictly between 0 and 1")
    return delta


def _validated_clock(value: Any) -> int:
    numeric = float(value)
    if (
        isinstance(value, bool)
        or not math.isfinite(numeric)
        or not numeric.is_integer()
        or numeric < 1.0
    ):
        raise ValueError("clock must be a positive integer")
    return int(numeric)


def _validated_observation(value: Any) -> float:
    observation = float(value)
    if not math.isfinite(observation):
        raise ValueError("ADWIN observations must be finite numbers")
    return observation


class ADWINDetector:
    """Expose the small ADWIN interface used by the streaming model."""

    def __init__(
        self,
        delta: float = DEFAULT_DELTA,
        clock: int = DEFAULT_CLOCK,
    ) -> None:
        self.delta = _validated_delta(delta)
        self.clock = _validated_clock(clock)
        self._detector = RiverADWIN(delta=self.delta, clock=self.clock)
        self._drift_detected = False

    @property
    def backend(self) -> str:
        return "river"

    @property
    def drift_detected(self) -> bool:
        return self._drift_detected

    @property
    def width(self) -> float:
        return float(self._detector.width)

    @property
    def estimation(self) -> float:
        return float(self._detector.estimation)

    def update(self, value: float) -> bool:
        self._detector.update(_validated_observation(value))
        self._drift_detected = bool(self._detector.drift_detected)
        return self._drift_detected

    def fresh(self) -> "ADWINDetector":
        return type(self)(delta=self.delta, clock=self.clock)

    def acknowledge_change(self) -> None:
        self._drift_detected = False
        self._detector._drift_detected = False

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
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
