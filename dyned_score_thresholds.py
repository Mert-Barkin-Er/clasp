"""Prequential threshold adaptation for the two-stage classifier.

Unlike the legacy threshold mixin, this component stores the combined scores
that were actually emitted before each training update.  It therefore never
re-scores old samples with a newer partition or model state.
"""
from collections import deque

import numpy as np


def _safe_divide(numerator, denominator):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


class ScoreThresholdOptimizer:
    """Windowed global-grid and per-label threshold optimization.

    The optimization target is mean example-based F-beta, with the same
    recall-safety idea used by the original ML-DynED threshold search.
    """

    def __init__(self, n_labels, fbeta=0.5, history_size=500,
                 min_samples=100, update_frequency=500,
                 recall_floor_fraction=0.5, initial_threshold=0.5,
                 grid=None):
        try:
            numeric_n_labels = float(n_labels)
        except (TypeError, ValueError):
            raise ValueError("n_labels must be a positive integer.")
        if (not np.isfinite(numeric_n_labels) or
                not numeric_n_labels.is_integer() or numeric_n_labels < 1):
            raise ValueError("n_labels must be positive.")
        self.n_labels = int(numeric_n_labels)
        if not np.isfinite(float(fbeta)) or float(fbeta) <= 0.0:
            raise ValueError("fbeta must be finite and positive.")
        if not np.isfinite(float(recall_floor_fraction)):
            raise ValueError("recall_floor_fraction must be finite.")
        if (not np.isfinite(float(initial_threshold)) or
                not 0.0 <= float(initial_threshold) <= 1.0):
            raise ValueError("initial_threshold must be finite and in [0, 1].")
        for name, value in {
            "history_size": history_size,
            "min_samples": min_samples,
            "update_frequency": update_frequency,
        }.items():
            number = float(value)
            if (not np.isfinite(number) or not number.is_integer() or number < 1):
                raise ValueError("%s must be a positive integer." % name)
        if not 0.0 <= float(recall_floor_fraction) <= 1.0:
            raise ValueError("recall_floor_fraction must lie in [0, 1].")
        self.fbeta = float(fbeta)
        # The independent floor prevents the legacy window_size < 100 bug.
        self.history_size = max(200, int(history_size), int(min_samples))
        self.min_samples = max(1, int(min_samples))
        self.update_frequency = max(1, int(update_frequency))
        self.recall_floor_fraction = float(
            np.clip(recall_floor_fraction, 0.0, 1.0)
        )
        self.thresholds = np.full(
            self.n_labels, float(initial_threshold), dtype=np.float64
        )
        if grid is None:
            grid = np.arange(0.05, 0.96, 0.05)
        self.grid = np.unique(np.asarray(grid, dtype=np.float64))
        if self.grid.ndim != 1 or len(self.grid) == 0:
            raise ValueError("grid must be a non-empty one-dimensional sequence.")
        if (not np.all(np.isfinite(self.grid)) or
                np.any((self.grid < 0.0) | (self.grid > 1.0))):
            raise ValueError("threshold grid values must lie in [0, 1].")

        self._score_history = deque(maxlen=self.history_size)
        self._label_history = deque(maxlen=self.history_size)
        self.total_observations = 0
        self.partition_resets = 0
        self.optimization_attempts = 0
        self.successful_updates = 0
        self._since_attempt = 0
        self.last_metrics = None

    def _validate_scores(self, scores):
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(scores) != self.n_labels:
            raise ValueError(
                "Expected %d scores, received %d."
                % (self.n_labels, len(scores))
            )
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must contain only finite values.")
        return np.clip(scores, 0.0, 1.0)

    def _validate_labels(self, y):
        y = np.asarray(y).reshape(-1)
        if len(y) != self.n_labels:
            raise ValueError(
                "Expected %d labels, received %d."
                % (self.n_labels, len(y))
            )
        try:
            finite = np.isfinite(y.astype(np.float64))
        except (TypeError, ValueError):
            raise ValueError("labels must contain only finite binary values.")
        if not np.all(finite) or not np.all((y == 0) | (y == 1)):
            raise ValueError("labels must contain only binary values 0 and 1.")
        return y.astype(np.int32)

    def predict(self, scores):
        scores = self._validate_scores(scores)
        return (scores >= self.thresholds).astype(np.int32)

    def observe(self, scores, y):
        """Record one prequential score/target pair and adapt when due."""
        self._score_history.append(self._validate_scores(scores).copy())
        self._label_history.append(self._validate_labels(y).copy())
        self.total_observations += 1
        self._since_attempt += 1
        if (
            len(self._score_history) >= self.min_samples
            and self._since_attempt >= self.update_frequency
        ):
            self._since_attempt = 0
            return self.optimize()
        return False

    def on_partition_change(self):
        """Discard incompatible scores while retaining learned thresholds."""
        self._score_history.clear()
        self._label_history.clear()
        self._since_attempt = 0
        self.partition_resets += 1

    @staticmethod
    def _parts(predictions, labels):
        tp = np.sum((predictions == 1) & (labels == 1), axis=1)
        fp = np.sum((predictions == 1) & (labels == 0), axis=1)
        fn = np.sum((predictions == 0) & (labels == 1), axis=1)
        return tp.astype(np.int32), fp.astype(np.int32), fn.astype(np.int32)

    def _metrics(self, parts):
        tp, fp, fn = parts
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        beta_sq = self.fbeta * self.fbeta
        fbeta = _safe_divide(
            (1.0 + beta_sq) * precision * recall,
            beta_sq * precision + recall,
        )
        return (
            float(np.mean(precision)),
            float(np.mean(recall)),
            float(np.mean(fbeta)),
        )

    @staticmethod
    def _score(metrics):
        precision, recall, fbeta = metrics
        return fbeta, precision, recall

    @staticmethod
    def _label_parts(y_column, prediction_column):
        return (
            ((y_column == 1) & (prediction_column == 1)).astype(np.int32),
            ((y_column == 0) & (prediction_column == 1)).astype(np.int32),
            ((y_column == 1) & (prediction_column == 0)).astype(np.int32),
        )

    def optimize(self):
        if len(self._score_history) < self.min_samples:
            return False

        self.optimization_attempts += 1
        scores = np.stack(tuple(self._score_history))
        labels = np.stack(tuple(self._label_history))

        current_predictions = (scores >= self.thresholds).astype(np.int32)
        current_parts = self._parts(current_predictions, labels)
        current_metrics = self._metrics(current_parts)
        recall_floor = self.recall_floor_fraction * current_metrics[1]
        best = {
            "thresholds": self.thresholds.copy(),
            "predictions": current_predictions.copy(),
            "parts": current_parts,
            "metrics": current_metrics,
        }

        def consider_full(candidate_thresholds):
            predictions = (scores >= candidate_thresholds).astype(np.int32)
            parts = self._parts(predictions, labels)
            metrics = self._metrics(parts)
            if (
                metrics[1] + 1e-12 >= recall_floor
                and self._score(metrics) > self._score(best["metrics"])
            ):
                best.update(
                    thresholds=candidate_thresholds.copy(),
                    predictions=predictions,
                    parts=parts,
                    metrics=metrics,
                )

        for threshold in self.grid:
            consider_full(
                np.full(self.n_labels, threshold, dtype=np.float64)
            )

        for label_index in range(self.n_labels):
            y_column = labels[:, label_index]
            old_column = best["predictions"][:, label_index]
            old_parts = self._label_parts(y_column, old_column)
            label_best = None
            candidates = np.unique(
                np.append(self.grid, best["thresholds"][label_index])
            )
            for threshold in candidates:
                new_column = (scores[:, label_index] >= threshold).astype(np.int32)
                if np.array_equal(new_column, old_column):
                    continue
                new_parts = self._label_parts(y_column, new_column)
                parts = tuple(
                    total - old + new
                    for total, old, new in zip(
                        best["parts"], old_parts, new_parts
                    )
                )
                metrics = self._metrics(parts)
                if metrics[1] + 1e-12 < recall_floor:
                    continue
                if (
                    label_best is None
                    or self._score(metrics) > self._score(label_best["metrics"])
                ):
                    label_best = {
                        "threshold": float(threshold),
                        "column": new_column,
                        "parts": parts,
                        "metrics": metrics,
                    }

            if (
                label_best is not None
                and self._score(label_best["metrics"])
                > self._score(best["metrics"])
            ):
                best["thresholds"][label_index] = label_best["threshold"]
                best["predictions"][:, label_index] = label_best["column"]
                best["parts"] = label_best["parts"]
                best["metrics"] = label_best["metrics"]

        self.last_metrics = {
            "precision": best["metrics"][0],
            "recall": best["metrics"][1],
            "fbeta": best["metrics"][2],
        }
        if self._score(best["metrics"]) > self._score(current_metrics):
            self.thresholds = best["thresholds"]
            self.successful_updates += 1
            return True
        return False

    def diagnostics(self):
        return {
            "history_size": len(self._score_history),
            "history_capacity": self.history_size,
            "min_samples": self.min_samples,
            "update_frequency": self.update_frequency,
            "total_observations": self.total_observations,
            "partition_resets": self.partition_resets,
            "optimization_attempts": self.optimization_attempts,
            "successful_updates": self.successful_updates,
            "thresholds": self.thresholds.tolist(),
            "last_metrics": self.last_metrics,
        }

    def state_dict(self):
        return {
            "n_labels": self.n_labels,
            "fbeta": self.fbeta,
            "history_size": self.history_size,
            "min_samples": self.min_samples,
            "update_frequency": self.update_frequency,
            "recall_floor_fraction": self.recall_floor_fraction,
            "grid": self.grid.astype(float).tolist(),
            "thresholds": self.thresholds.astype(float).tolist(),
            "score_history": [
                value.astype(float).tolist() for value in self._score_history
            ],
            "label_history": [
                value.astype(int).tolist() for value in self._label_history
            ],
            "total_observations": self.total_observations,
            "partition_resets": self.partition_resets,
            "optimization_attempts": self.optimization_attempts,
            "successful_updates": self.successful_updates,
            "since_attempt": self._since_attempt,
            "last_metrics": None if self.last_metrics is None else dict(self.last_metrics),
        }

    def load_state_dict(self, state):
        numeric_n_labels = float(state["n_labels"])
        if (not np.isfinite(numeric_n_labels) or
                not numeric_n_labels.is_integer() or numeric_n_labels < 1):
            raise ValueError("n_labels must be a positive integer.")
        n_labels = int(numeric_n_labels)
        integer_config = {}
        for name in ("history_size", "min_samples", "update_frequency"):
            number = float(state[name])
            if (not np.isfinite(number) or not number.is_integer() or number < 1):
                raise ValueError("%s must be a positive integer." % name)
            integer_config[name] = int(number)
        recall_floor = float(state["recall_floor_fraction"])
        if not np.isfinite(recall_floor) or not 0.0 <= recall_floor <= 1.0:
            raise ValueError("recall_floor_fraction must lie in [0, 1].")
        candidate = type(self)(
            n_labels=n_labels,
            fbeta=float(state["fbeta"]),
            history_size=integer_config["history_size"],
            min_samples=integer_config["min_samples"],
            update_frequency=integer_config["update_frequency"],
            recall_floor_fraction=recall_floor,
            initial_threshold=0.5,
            grid=state["grid"],
        )
        if candidate.history_size != integer_config["history_size"]:
            raise ValueError("history_size state is below the independent floor.")
        thresholds = np.asarray(state["thresholds"], dtype=np.float64)
        if (thresholds.shape != (n_labels,) or
                not np.all(np.isfinite(thresholds)) or
                np.any((thresholds < 0.0) | (thresholds > 1.0))):
            raise ValueError(
                "thresholds must be a finite length-n_labels vector in [0, 1]."
            )

        score_values = list(state.get("score_history", []))
        label_values = list(state.get("label_history", []))
        if len(score_values) != len(label_values):
            raise ValueError("score and label histories must have equal lengths.")
        if len(score_values) > candidate.history_size:
            raise ValueError("history exceeds the configured capacity.")
        validated_scores = []
        validated_labels = []
        for value in score_values:
            raw = np.asarray(value, dtype=np.float64).reshape(-1)
            if np.any((raw < 0.0) | (raw > 1.0)):
                raise ValueError("historical scores must lie in [0, 1].")
            validated_scores.append(candidate._validate_scores(raw).copy())
        for value in label_values:
            validated_labels.append(candidate._validate_labels(value).copy())

        counter_names = (
            "total_observations", "partition_resets", "optimization_attempts",
            "successful_updates", "since_attempt",
        )
        counters = {}
        for name in counter_names:
            number = float(state.get(name, 0))
            if (not np.isfinite(number) or not number.is_integer() or
                    number < 0):
                raise ValueError(
                    "%s must be a non-negative integer." % name
                )
            counters[name] = int(number)
        if counters["total_observations"] < len(validated_scores):
            raise ValueError("total_observations cannot be smaller than history.")
        if counters["successful_updates"] > counters["optimization_attempts"]:
            raise ValueError("successful_updates cannot exceed attempts.")

        metrics = state.get("last_metrics")
        if metrics is not None:
            if set(metrics) != {"precision", "recall", "fbeta"}:
                raise ValueError("last_metrics has an invalid schema.")
            metric_values = np.asarray(list(metrics.values()), dtype=np.float64)
            if (not np.all(np.isfinite(metric_values)) or
                    np.any((metric_values < 0.0) | (metric_values > 1.0))):
                raise ValueError("last_metrics values must be finite and in [0, 1].")

        candidate.thresholds = thresholds.copy()
        candidate._score_history.extend(validated_scores)
        candidate._label_history.extend(validated_labels)
        candidate.total_observations = counters["total_observations"]
        candidate.partition_resets = counters["partition_resets"]
        candidate.optimization_attempts = counters["optimization_attempts"]
        candidate.successful_updates = counters["successful_updates"]
        candidate._since_attempt = counters["since_attempt"]
        candidate.last_metrics = None if metrics is None else dict(metrics)
        self.__dict__.clear()
        self.__dict__.update(candidate.__dict__)
        return self

    @classmethod
    def from_state_dict(cls, state):
        instance = cls(n_labels=int(state["n_labels"]))
        return instance.load_state_dict(state)
