"""Online decision rules for combined multi-label scores."""
import math

import numpy as np

from dyned_two_stage import DecayedMean


class AdaptiveTopH:
    """Bounded decayed-Hoeffding label-cardinality top-h decision.

    Cardinality is tracked as a fraction in [0, 1]. Ties are resolved by
    ascending label index, so prediction is deterministic.
    """

    def __init__(self, n_labels, decay_rate=0.001, confidence=0.05,
                 initial_cardinality=1):
        try:
            labels = float(n_labels)
            initial = float(initial_cardinality)
            decay = float(decay_rate)
            delta = float(confidence)
        except (TypeError, ValueError):
            raise ValueError("Top-h configuration values must be numeric.")
        if not math.isfinite(labels) or not labels.is_integer() or labels < 1:
            raise ValueError("n_labels must be a positive integer.")
        if (not math.isfinite(initial) or not initial.is_integer()
                or initial < 0 or initial > labels):
            raise ValueError(
                "initial_cardinality must be an integer in [0, n_labels]."
            )
        if not math.isfinite(decay) or decay < 0.0:
            raise ValueError("decay_rate must be finite and non-negative.")
        if not math.isfinite(delta) or not 0.0 < delta < 1.0:
            raise ValueError("confidence must lie strictly between 0 and 1.")
        self.n_labels = int(labels)
        self.initial_cardinality = int(initial)
        self.mean_tracker = DecayedMean(decay, delta)
        self.h = self.initial_cardinality
        self.n_updates = 0
        self.n_changes = 0

    @property
    def mean_cardinality(self):
        if self.mean_tracker.effective_sample_size <= 0.0:
            return float(self.initial_cardinality)
        return float(self.mean_tracker.mean * self.n_labels)

    @property
    def cardinality_bound(self):
        return float(self.mean_tracker.hoeffding_bound(1.0) * self.n_labels)

    def update(self, cardinality, timestamp):
        try:
            count = float(cardinality)
            numeric_timestamp = float(timestamp)
        except (TypeError, ValueError):
            raise ValueError("cardinality and timestamp must be numeric.")
        if (not math.isfinite(count) or not count.is_integer()
                or count < 0 or count > self.n_labels):
            raise ValueError("cardinality must be an integer in [0, n_labels].")
        if (not math.isfinite(numeric_timestamp) or
                not numeric_timestamp.is_integer() or numeric_timestamp < 1):
            raise ValueError("timestamp must be a positive integer.")
        self.mean_tracker.update(
            count / self.n_labels, int(numeric_timestamp)
        )
        self.n_updates += 1
        if abs(self.mean_cardinality - self.h) > self.cardinality_bound:
            new_h = int(np.clip(
                int(np.rint(self.mean_cardinality)), 0, self.n_labels
            ))
            if new_h != self.h:
                self.h = new_h
                self.n_changes += 1
        return self.h

    def predict(self, scores, eligible_labels=None):
        """Select up to h labels, optionally restricted to the hard gate."""
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 1 or scores.shape != (self.n_labels,):
            raise ValueError("scores must be a length-n_labels vector.")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must contain only finite values.")
        if eligible_labels is None:
            eligible = np.arange(self.n_labels, dtype=np.int64)
        else:
            raw = np.asarray(tuple(eligible_labels))
            if raw.ndim != 1:
                raise ValueError("eligible_labels must be one-dimensional.")
            try:
                numeric = raw.astype(np.float64)
            except (TypeError, ValueError):
                raise ValueError("eligible_labels must contain integer indices.")
            if (not np.all(np.isfinite(numeric)) or
                    not np.all(numeric == np.floor(numeric))):
                raise ValueError("eligible_labels must contain integer indices.")
            eligible = np.unique(numeric.astype(np.int64))
            if (eligible.size and
                    (eligible[0] < 0 or eligible[-1] >= self.n_labels)):
                raise ValueError("eligible label index is out of range.")
        prediction = np.zeros(self.n_labels, dtype=np.int32)
        count = min(self.h, int(eligible.size))
        if count:
            order = np.lexsort((eligible, -scores[eligible]))
            prediction[eligible[order[:count]]] = 1
        return prediction

    def reset(self):
        self.mean_tracker.reset()
        self.h = self.initial_cardinality
        self.n_updates = 0
        self.n_changes = 0
        return self

    def diagnostics(self):
        return {
            "h": int(self.h),
            "initial_cardinality": int(self.initial_cardinality),
            "mean_cardinality": float(self.mean_cardinality),
            "cardinality_bound": float(self.cardinality_bound),
            "effective_sample_size": float(
                self.mean_tracker.effective_sample_size
            ),
            "n_updates": int(self.n_updates),
            "n_changes": int(self.n_changes),
        }


__all__ = ["AdaptiveTopH"]
