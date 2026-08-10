"""Public facade for ML-DynED with logistic label-cluster activation."""
from collections import deque
from dataclasses import asdict, dataclass, replace
import pickle

import numpy as np
from tqdm import tqdm

from dyned_decision import AdaptiveTopH
from dyned_label_clusters import LabelClusterConfig, LabelClusterManager
from dyned_score_thresholds import ScoreThresholdOptimizer
from dyned_two_stage import (
    GateSelection,
    OnlineBinaryRelevance,
    OnlineClusterActivation,
    TwoStageLabelClusterModel,
    TwoStagePrediction,
)


@dataclass(frozen=True)
class TwoStageConfig:
    """Tuning parameters for ML-DynED without feature micro-clusters."""

    cooccurrence_decay: float = 0.001
    confidence: float = 0.05
    global_min_effective_samples: float = 200.0
    cohesion_min_effective_samples: float = 50.0
    max_cluster_size: int = 12
    louvain_resolution: float = 1.0
    cluster_method: str = "auto"
    affinity_edge_threshold: float = 0.0
    forced_recluster_interval: object = None
    disarmed_warning_after_samples: object = None
    partition_mode: str = "adaptive"
    enable_global_trigger: bool = True
    enable_cohesion_trigger: bool = True
    random_label_clusters: bool = False
    nursery_min_label_mass: object = None

    activation_learning_rate: float = 0.05
    activation_l2: float = 0.0
    activation_preprocessing: str = "sparse_rms"
    activation_scaler_decay: float = 0.0
    activation_scaler_clip: object = 10.0
    activation_scaler_floor: float = 0.01
    gate_threshold: float = 0.05
    gate_margin: int = 1
    stage_coupling_gamma: float = 1.0

    decision_mode: str = "threshold"
    top_h_initial_cardinality: int = 1

    stage2_learning_rate: float = 0.05
    stage2_l2: float = 0.0
    migration_learning_rate_boost: float = 2.0
    migration_adaptation_updates: int = 20

    threshold_fbeta: float = 0.5
    threshold_history_size: int = 500
    threshold_min_samples: int = 100
    threshold_update_frequency: int = 500
    threshold_recall_floor_fraction: float = 0.5
    initial_label_threshold: float = 0.5

    random_state: int = 0
    event_history_size: int = 100
    stage2_preprocessing: str = "sparse_rms"
    stage2_scaler_decay: float = 0.0
    stage2_scaler_clip: object = 10.0
    stage2_scaler_floor: float = 0.01

@dataclass(frozen=True)
class PredictionTrace:
    """Immutable-by-contract details of one prequential prediction."""

    sample_index: int
    partition_version: int
    partition: tuple
    features: np.ndarray
    stage1_scores: np.ndarray
    gate: GateSelection
    label_probabilities: np.ndarray
    combined_scores: np.ndarray
    prediction: np.ndarray
    decision_mode: str = "threshold"
    decision_h: object = None

    def as_dict(self):
        return {
            "sample_index": int(self.sample_index),
            "partition_version": int(self.partition_version),
            "partition": tuple(tuple(cluster) for cluster in self.partition),
            "activation_scores": self.stage1_scores.astype(float).tolist(),
            "stage1_scores": self.stage1_scores.astype(float).tolist(),
            "gated_clusters": tuple(self.gate.gated_clusters),
            "label_probabilities": self.label_probabilities.astype(float).tolist(),
            "combined_scores": self.combined_scores.astype(float).tolist(),
            "prediction": self.prediction.astype(int).tolist(),
            "decision_mode": self.decision_mode,
            "decision_h": self.decision_h,
        }


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class TwoStageMLDynED:
    """Streaming two-stage classifier with adaptive label partitions.

    The familiar ``predict(x)`` then ``learn_one(x, y)`` workflow is
    preserved. Online logistic models activate label clusters without using
    feature micro-clusters; only activated clusters are scored, and only truly
    active clusters train their binary-relevance label models.
    """

    ARCHITECTURE_VERSION = "no_feature_clusters_v2"

    def __init__(self, n_labels, config=None, stage2_factory=None,
                 stage2_drift_response=None, **overrides):
        try:
            numeric_n_labels = float(n_labels)
        except (TypeError, ValueError):
            raise ValueError("n_labels must be a positive integer.")
        if (not np.isfinite(numeric_n_labels) or
                not numeric_n_labels.is_integer() or numeric_n_labels < 1):
            raise ValueError("n_labels must be positive.")
        self.n_labels = int(numeric_n_labels)
        if config is None:
            config = TwoStageConfig()
        elif isinstance(config, dict):
            config = TwoStageConfig(**config)
        elif not isinstance(config, TwoStageConfig):
            raise TypeError("config must be TwoStageConfig, a dict, or None.")
        if overrides:
            config = replace(config, **overrides)
        self.config = config
        self.architecture_version = self.ARCHITECTURE_VERSION

        partition_config = LabelClusterConfig(
            decay_rate=self.config.cooccurrence_decay,
            confidence=self.config.confidence,
            global_min_effective_samples=(
                self.config.global_min_effective_samples
            ),
            cluster_min_effective_samples=(
                self.config.cohesion_min_effective_samples
            ),
            max_cluster_size=self.config.max_cluster_size,
            resolution=self.config.louvain_resolution,
            cluster_method=(
                "random_matched" if self.config.random_label_clusters
                else self.config.cluster_method
            ),
            edge_threshold=self.config.affinity_edge_threshold,
            louvain_seed=self.config.random_state,
            forced_recluster_interval=self.config.forced_recluster_interval,
            disarmed_warning_after_samples=(
                self.config.disarmed_warning_after_samples
            ),
            trigger_history_size=self.config.event_history_size,
            start_in_warmup=self.config.partition_mode != "flat",
            enable_global_trigger=self.config.enable_global_trigger,
            enable_cohesion_trigger=self.config.enable_cohesion_trigger,
            freeze_after_warmup=self.config.partition_mode in {"frozen", "flat"},
            nursery_min_label_mass=self.config.nursery_min_label_mass,
        )
        self.partition_manager = LabelClusterManager(
            n_labels=self.n_labels, config=partition_config
        )
        initial_partition = self.partition_manager.partition

        activation = OnlineClusterActivation(
            n_labels=self.n_labels,
            partition=initial_partition,
            learning_rate=self.config.activation_learning_rate,
            l2=self.config.activation_l2,
            preprocessing=self.config.activation_preprocessing,
            scaler_decay=self.config.activation_scaler_decay,
            scaler_clip=self.config.activation_scaler_clip,
            scaler_floor=self.config.activation_scaler_floor,
        )
        stage2 = OnlineBinaryRelevance(
            n_labels=self.n_labels,
            learning_rate=self.config.stage2_learning_rate,
            l2=self.config.stage2_l2,
            model_factory=stage2_factory,
            drift_response=stage2_drift_response,
            drift_learning_rate_boost=(
                self.config.migration_learning_rate_boost
            ),
            drift_adaptation_updates=(
                self.config.migration_adaptation_updates
            ),
            preprocessing=self.config.stage2_preprocessing,
            scaler_decay=self.config.stage2_scaler_decay,
            scaler_clip=self.config.stage2_scaler_clip,
            scaler_floor=self.config.stage2_scaler_floor,
            conditional_training=True,
        )
        self.model = TwoStageLabelClusterModel(
            n_labels=self.n_labels,
            partition=initial_partition,
            gamma=self.config.stage_coupling_gamma,
            gate_threshold=self.config.gate_threshold,
            r_margin=self.config.gate_margin,
            gate_decay=self.config.cooccurrence_decay,
            delta=self.config.confidence,
            activation=activation,
            stage2=stage2,
        )

        self.threshold_optimizer = ScoreThresholdOptimizer(
            n_labels=self.n_labels,
            fbeta=self.config.threshold_fbeta,
            history_size=self.config.threshold_history_size,
            min_samples=self.config.threshold_min_samples,
            update_frequency=self.config.threshold_update_frequency,
            recall_floor_fraction=(
                self.config.threshold_recall_floor_fraction
            ),
            initial_threshold=self.config.initial_label_threshold,
        )
        self.top_h_tracker = AdaptiveTopH(
            n_labels=self.n_labels,
            decay_rate=self.config.cooccurrence_decay,
            confidence=self.config.confidence,
            initial_cardinality=self.config.top_h_initial_cardinality,
        )

        self.samples_seen = 0
        self.partition_version = 0
        self._last_trace = None
        self._event_history = deque(maxlen=self.config.event_history_size)
        self._metric_samples = 0
        self._true_label_count = 0
        self._true_cluster_count = 0
        self._missed_labels = 0
        self._activation_missed_labels = 0
        self._br_missed_labels = 0
        self._activation_missed_clusters = 0
        self._false_positive_activated_clusters = 0
        self._activators_scored = 0
        self._activators_trained = 0
        self._labels_scored = 0
        self._labels_trained = 0
        self._training_samples_counted = 0
        self.serialization_callback_omitted = False
        self._seen_positive_labels = set()

    @property
    def partition(self):
        return self.partition_manager.partition

    @property
    def label_thresholds(self):
        return self.threshold_optimizer.thresholds.astype(float).tolist()

    @property
    def partition_change_count(self):
        return int(sum(self.partition_manager.diagnostics["event_counts"].values()))

    @property
    def drift_count(self):
        counts = self.partition_manager.diagnostics["event_counts"]
        return int(sum(
            count for reason, count in counts.items()
            if not reason.startswith("warmup_")
        ))

    def _validate_features(self, x):
        features = np.asarray(x, dtype=np.float64)
        if features.ndim != 1 or not np.all(np.isfinite(features)):
            raise ValueError("x must be a finite one-dimensional feature vector.")
        return features

    def _validate_labels(self, y):
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != self.n_labels:
            raise ValueError("y must be a length-n_labels binary vector.")
        try:
            finite = np.isfinite(labels.astype(np.float64))
        except (TypeError, ValueError):
            raise ValueError("y must contain finite binary values.")
        if not np.all(finite) or not np.all((labels == 0) | (labels == 1)):
            raise ValueError("y must contain only binary values 0 and 1.")
        return labels.astype(np.int32)

    def _trace_matches(self, trace, features):
        return (
            trace is not None
            and trace.sample_index == self.samples_seen + 1
            and trace.partition_version == self.partition_version
            and trace.partition == self.partition
            and np.array_equal(trace.features, features)
        )

    def predict_detailed(self, x):
        features = self._validate_features(x)
        result = self.model.score(features, self.partition)
        eligible_labels = tuple(
            label
            for cluster_index in result.gate.gated_clusters
            for label in self.partition[cluster_index]
        )
        if self.config.decision_mode == "threshold":
            prediction = self.threshold_optimizer.predict(result.combined_scores)
            eligible_mask = np.zeros(self.n_labels, dtype=bool)
            eligible_mask[np.asarray(
                eligible_labels, dtype=np.int64
            )] = True
            prediction = np.logical_and(
                prediction.astype(bool), eligible_mask
            ).astype(np.int32)
            decision_h = None
        else:
            prediction = self.top_h_tracker.predict(
                result.combined_scores,
                eligible_labels=eligible_labels,
            )
            decision_h = int(self.top_h_tracker.h)
        trace = PredictionTrace(
            sample_index=self.samples_seen + 1,
            partition_version=self.partition_version,
            partition=self.partition,
            features=features.copy(),
            stage1_scores=result.stage1_scores.copy(),
            gate=result.gate,
            label_probabilities=result.label_probabilities.copy(),
            combined_scores=result.combined_scores.copy(),
            prediction=prediction.copy(),
            decision_mode=self.config.decision_mode,
            decision_h=decision_h,
        )
        self._last_trace = trace
        return trace

    def _trace_for(self, x):
        features = self._validate_features(x)
        if self._trace_matches(self._last_trace, features):
            return self._last_trace
        return self.predict_detailed(features)

    def predict_scores(self, x):
        return self._trace_for(x).combined_scores.copy()

    predict_proba = predict_scores

    def predict_scores_batch(self, X):
        rows = [self.model.predict_scores(x, self.partition) for x in X]
        if not rows:
            return np.zeros((0, self.n_labels), dtype=np.float64)
        return np.vstack(rows)

    def predict(self, x):
        return self._trace_for(x).prediction.astype(int).tolist()

    def _core_prediction(self, trace):
        return TwoStagePrediction(
            stage1_scores=trace.stage1_scores,
            gate=trace.gate,
            label_probabilities=trace.label_probabilities,
            combined_scores=trace.combined_scores,
        )

    def _record_prediction_diagnostics(self, trace, labels):
        threshold_values = (
            self.threshold_optimizer.thresholds
            if self.config.decision_mode == "threshold" else None
        )
        emitted_prediction = (
            trace.prediction
            if self.config.decision_mode == "top_h" else None
        )
        details = self.model.error_diagnostics(
            labels,
            trace.partition,
            self._core_prediction(trace),
            thresholds=threshold_values,
            prediction=emitted_prediction,
        )
        self._metric_samples += 1
        self._true_label_count += len(details["true_labels"])
        self._true_cluster_count += len(details["true_active_clusters"])
        self._missed_labels += len(details["false_negative_labels"])
        self._activation_missed_labels += len(
            details["activation_missed_labels"]
        )
        self._br_missed_labels += len(details["br_missed_labels"])
        self._activation_missed_clusters += len(
            details["activation_missed_clusters"]
        )
        self._false_positive_activated_clusters += len(
            details["false_positive_activated_clusters"]
        )
        self._activators_scored += len(trace.stage1_scores)
        self._labels_scored += sum(
            len(trace.partition[index])
            for index in trace.gate.gated_clusters
        )

    @staticmethod
    def _event_summary(event):
        return {
            "sample_index": int(event.sample_index),
            "reason": event.reason,
            "old_partition": [list(part) for part in event.old_parts],
            "new_partition": [list(part) for part in event.new_parts],
            "moved_labels": list(event.moved_labels),
            "conditioning_changed_labels": list(
                event.conditioning_changed_labels
            ),
            "preserved_cluster_ids": list(event.preserved_cluster_ids),
            "state_carried_cluster_ids": list(
                event.state_carried_cluster_ids
            ),
            "affected_cluster_ids": list(event.affected_cluster_ids),
            "clustering_backend": event.clustering_backend,
        }

    def _initialize_nursery_models(self):
        nursery = set(range(self.n_labels)) - self._seen_positive_labels
        self.model.stage2.reset_labels(nursery)

    def _handle_partition_event(self, event):
        same_width = len(event.old_parts) == len(event.new_parts)
        stable_majority = (
            same_width
            and 2 * len(event.preserved_cluster_ids) > len(event.new_parts)
        )
        self.model.on_partition_change(
            event.old_parts,
            event.new_parts,
            moved_labels=event.conditioning_changed_labels,
            preserve_gate_history=stable_majority,
        )
        self.partition_version += 1
        if self.config.decision_mode == "threshold":
            self.threshold_optimizer.on_partition_change()
        if event.reason in {"warmup_complete", "warmup_forced", "warmup_forced_interval"}:
            self._initialize_nursery_models()
        summary = self._event_summary(event)
        self._event_history.append(summary)
        return summary

    def force_recluster(self, reason="manual"):
        """Run an explicit full repartition and migrate state if it changes."""
        was_warmup = bool(self.partition_manager.diagnostics["warmup"])
        event = self.partition_manager.force_recluster(
            sample_index=self.samples_seen, reason=reason
        )
        if event is None:
            if was_warmup:
                self._initialize_nursery_models()
            return None
        self._last_trace = None
        return self._handle_partition_event(event)

    def watch_trigger_fires_from(self, sample_index):
        """Record the first structural-trigger fire from a known drift point."""
        self.partition_manager.watch_trigger_fires_from(sample_index)
        return self

    def learn_one(self, x, y, prediction_trace=None,
                  record_metrics=True):
        features = self._validate_features(x)
        labels = self._validate_labels(y)
        trace = prediction_trace
        if not self._trace_matches(trace, features):
            trace = self._trace_for(features)
        if record_metrics:
            self._record_prediction_diagnostics(trace, labels)

        training = self.model.train(features, labels, trace.partition)
        self._activators_trained += int(
            training["activation_model_update_count"]
        )
        self._labels_trained += int(training["model_update_count"])
        self._training_samples_counted += 1
        if self.config.decision_mode == "threshold":
            self.threshold_optimizer.observe(trace.combined_scores, labels)
        else:
            self.top_h_tracker.update(
                int(np.sum(labels)), trace.sample_index
            )

        positive_labels = set(
            int(label) for label in np.flatnonzero(labels)
        )
        self._seen_positive_labels.update(positive_labels)

        manager_was_warmup = bool(
            self.partition_manager.diagnostics["warmup"]
        )
        event = self.partition_manager.update(labels, trace.sample_index)
        if event is not None:
            self._handle_partition_event(event)
        elif (
            manager_was_warmup
            and not self.partition_manager.diagnostics["warmup"]
        ):
            self._initialize_nursery_models()

        self.samples_seen = trace.sample_index
        self._last_trace = None
        return self

    partial_fit = learn_one

    def fit(self, X, Y, show_progress=True):
        if len(X) != len(Y):
            raise ValueError("X and Y must have the same number of samples.")
        iterator = zip(X, Y)
        iterator = tqdm(
            iterator,
            total=len(X),
            desc="   Training no-feature-clusters model",
            disable=not show_progress,
        )
        for x, y in iterator:
            trace = self.predict_detailed(x)
            self.learn_one(
                x,
                y,
                prediction_trace=trace,
                record_metrics=False,
            )
        return self

    def reset_evaluation_diagnostics(self):
        """Reset metric/compute counters without changing learned state."""
        self._metric_samples = 0
        self._true_label_count = 0
        self._true_cluster_count = 0
        self._missed_labels = 0
        self._activation_missed_labels = 0
        self._br_missed_labels = 0
        self._activation_missed_clusters = 0
        self._false_positive_activated_clusters = 0
        self._activators_scored = 0
        self._activators_trained = 0
        self._labels_scored = 0
        self._labels_trained = 0
        self._training_samples_counted = 0
        return self

    def diagnostics(self):
        label_denominator = max(1, self._true_label_count)
        cluster_denominator = max(1, self._true_cluster_count)
        partition_diagnostics = self.partition_manager.diagnostics
        diagnostics = {
            "samples_seen": int(self.samples_seen),
            "feature_microclusters_enabled": False,
            "partition_version": int(self.partition_version),
            "partition": [list(cluster) for cluster in self.partition],
            "partition_changes": int(self.partition_change_count),
            "structural_drifts": int(self.drift_count),
            "partition_manager": partition_diagnostics,
            "model": self.model.diagnostics(),
            "thresholds": self.threshold_optimizer.diagnostics(),
            "decision": {
                "mode": self.config.decision_mode,
                "top_h": self.top_h_tracker.diagnostics(),
            },
            "error_decomposition": {
                "prequential_samples": int(self._metric_samples),
                "true_labels": int(self._true_label_count),
                "true_active_clusters": int(self._true_cluster_count),
                "missed_labels": int(self._missed_labels),
                "activation_missed_labels": int(
                    self._activation_missed_labels
                ),
                "br_missed_labels": int(self._br_missed_labels),
                "activation_missed_clusters": int(
                    self._activation_missed_clusters
                ),
                "false_positive_activated_clusters": int(
                    self._false_positive_activated_clusters
                ),
                "label_miss_rate": self._missed_labels / label_denominator,
                "activation_label_miss_rate": (
                    self._activation_missed_labels / label_denominator
                ),
                "br_label_miss_rate": (
                    self._br_missed_labels / label_denominator
                ),
                "activation_cluster_miss_rate": (
                    self._activation_missed_clusters / cluster_denominator
                ),
            },
            "compute": {
                "activators_scored": int(self._activators_scored),
                "activators_trained": int(self._activators_trained),
                "labels_scored": int(self._labels_scored),
                "labels_trained": int(self._labels_trained),
                "flat_scoring_equivalent": int(
                    self._metric_samples * self.n_labels
                ),
                "flat_training_equivalent": int(
                    self._training_samples_counted * self.n_labels
                ),
            },
            "partition_event_history": list(self._event_history),
            "nursery": {
                "labels": list(
                    partition_diagnostics.get(
                        "nursery_labels", ()
                    )
                ),
                "ready_labels": list(
                    partition_diagnostics.get(
                        "nursery_ready_labels", ()
                    )
                ),
                "seen_positive_labels": sorted(self._seen_positive_labels),
            },
            "serialization_callback_omitted": bool(
                self.serialization_callback_omitted
            ),
        }
        return _json_safe(diagnostics)

    def dumps(self):
        """Serialize all independently testable state blocks for continuation."""
        try:
            return pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, AttributeError, TypeError):
            callback = self.model.stage2.drift_response
            if callback is None:
                raise
            previous_note = self.serialization_callback_omitted
            self.model.stage2.drift_response = None
            self.serialization_callback_omitted = True
            try:
                return pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
            finally:
                self.model.stage2.drift_response = callback
                self.serialization_callback_omitted = previous_note

    @classmethod
    def loads(cls, payload, stage2_drift_response=None):
        """Restore a checkpoint created by :meth:`dumps`.

        ``pickle`` can execute code while loading.  Only pass checkpoints from
        a trusted source.  A runtime drift callback omitted during serialization
        can be rebound explicitly with ``stage2_drift_response``.
        """
        model = pickle.loads(payload)
        if not isinstance(model, cls):
            raise TypeError("Serialized payload is not a TwoStageMLDynED model.")
        if (getattr(model, "architecture_version", None) !=
                cls.ARCHITECTURE_VERSION):
            raise ValueError(
                "Legacy feature-micro-cluster checkpoints and ungated "
                "checkpoints are incompatible with this "
                "no-feature-clusters architecture."
            )
        stage1 = getattr(model.model, "stage1", None)
        activation = getattr(model.model, "activation", None)
        if stage1 is not None and stage1 is not activation:
            raise ValueError(
                "Checkpoint contains feature-cluster state and is not a "
                "no-feature-clusters checkpoint."
            )
        if not isinstance(
                activation,
                OnlineClusterActivation):
            raise ValueError(
                "Checkpoint has no online label-cluster activation state."
            )
        stage2 = model.model.stage2
        if not getattr(stage2, "conditional_training", False):
            raise ValueError(
                "Checkpoint contains unconditional stage-2 learners and is "
                "not a selective label-cluster checkpoint."
            )
        if stage2_drift_response is not None:
            model.model.stage2.drift_response = stage2_drift_response
            model.serialization_callback_omitted = False
        return model

    def config_dict(self):
        return asdict(self.config)


__all__ = ["PredictionTrace", "TwoStageConfig", "TwoStageMLDynED"]
