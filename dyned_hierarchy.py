"""Public facade for ML-DynED with logistic label-cluster activation."""
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from dyned_adwin import ADWINDetector
from dyned_decision import AdaptiveTopH
from dyned_label_clusters import LabelClusterConfig, LabelClusterManager
from dyned_score_thresholds import ScoreThresholdOptimizer
from dyned_two_stage import (
    GateSelection,
    OnlineBinaryRelevance,
    OnlineClusterActivation,
    TwoStageLabelClusterModel,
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

    enable_adwin: bool = True
    adwin_delta: float = 0.002
    adwin_clock: int = 32
    adwin_retrain_window_size: int = 1000
    adwin_deterioration_only: bool = True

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

    ARCHITECTURE_VERSION = "no_feature_clusters_v3_adwin"

    def __init__(self, n_labels, config=None, **overrides):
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
        self._validate_adwin_config()

        self.partition_manager = self._new_partition_manager()
        self.model = self._new_model(self.partition_manager.partition)
        self.threshold_optimizer = self._new_threshold_optimizer()
        self.top_h_tracker = self._new_top_h_tracker()

        self.samples_seen = 0
        self.partition_version = 0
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
        self._seen_positive_labels = set()

        self._adwin_detector = (
            self._new_adwin_detector() if self.config.enable_adwin else None
        )
        self._adwin_buffer = deque(
            maxlen=int(self.config.adwin_retrain_window_size)
        )
        self._adwin_raw_change_count = 0
        self._adwin_drift_count = 0
        self._adwin_retrain_count = 0
        self._adwin_partition_change_count = 0
        self._adwin_replayed_samples = 0
        self._adwin_replayed_activators_scored = 0
        self._adwin_replayed_labels_scored = 0
        self._adwin_replayed_activator_updates = 0
        self._adwin_replayed_label_updates = 0
        self._adwin_last_replay_size = 0
        self._adwin_last_drift_sample = None
        self._adwin_last_loss = None
        self._adwin_history = deque(maxlen=self.config.event_history_size)

    def _validate_adwin_config(self):
        try:
            delta = float(self.config.adwin_delta)
        except (TypeError, ValueError):
            raise ValueError("adwin_delta must lie in (0, 1)")
        if not np.isfinite(delta) or not 0.0 < delta < 1.0:
            raise ValueError("adwin_delta must lie in (0, 1)")
        for name in ("adwin_clock", "adwin_retrain_window_size"):
            value = getattr(self.config, name)
            if isinstance(value, (bool, np.bool_)):
                raise ValueError("%s must be a positive integer" % name)
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                raise ValueError("%s must be a positive integer" % name)
            if (
                not np.isfinite(numeric)
                or not numeric.is_integer()
                or numeric < 1
            ):
                raise ValueError("%s must be a positive integer" % name)

    def _new_partition_manager(self):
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
        return LabelClusterManager(
            n_labels=self.n_labels, config=partition_config
        )

    def _new_model(self, partition):
        activation = OnlineClusterActivation(
            n_labels=self.n_labels,
            partition=partition,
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
        return TwoStageLabelClusterModel(
            n_labels=self.n_labels,
            partition=partition,
            gamma=self.config.stage_coupling_gamma,
            gate_threshold=self.config.gate_threshold,
            r_margin=self.config.gate_margin,
            gate_decay=self.config.cooccurrence_decay,
            delta=self.config.confidence,
            activation=activation,
            stage2=stage2,
        )

    def _new_threshold_optimizer(self):
        return ScoreThresholdOptimizer(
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

    def _new_top_h_tracker(self):
        return AdaptiveTopH(
            n_labels=self.n_labels,
            decay_rate=self.config.cooccurrence_decay,
            confidence=self.config.confidence,
            initial_cardinality=self.config.top_h_initial_cardinality,
        )

    def _new_adwin_detector(self):
        return ADWINDetector(
            delta=float(self.config.adwin_delta),
            clock=int(self.config.adwin_clock),
        )

    @property
    def partition(self):
        return self.partition_manager.partition

    @property
    def partition_change_count(self):
        structural = sum(
            self.partition_manager.diagnostics["event_counts"].values()
        )
        return int(structural + self._adwin_partition_change_count)

    @property
    def drift_count(self):
        counts = self.partition_manager.diagnostics["event_counts"]
        return int(sum(
            count for reason, count in counts.items()
            if (
                not reason.startswith("warmup_")
                and reason != "adwin_retrain"
            )
        ))

    @property
    def adwin_drift_count(self):
        return int(self._adwin_drift_count)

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
        return trace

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
            trace,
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

    def watch_trigger_fires_from(self, sample_index):
        """Record the first structural-trigger fire from a known drift point."""
        self.partition_manager.watch_trigger_fires_from(sample_index)
        return self

    def _trim_adwin_buffer(self, retained_width):
        if not self._adwin_buffer:
            return []
        try:
            width = int(np.ceil(float(retained_width)))
        except (TypeError, ValueError, OverflowError):
            width = len(self._adwin_buffer)
        width = max(1, min(width, len(self._adwin_buffer)))
        retained = list(self._adwin_buffer)[-width:]
        self._adwin_buffer = deque(
            retained, maxlen=int(self.config.adwin_retrain_window_size)
        )
        return retained

    @staticmethod
    def _same_partition_groups(left, right):
        return {
            frozenset(int(label) for label in part) for part in left
        } == {
            frozenset(int(label) for label in part) for part in right
        }

    def _call_adwin(self, name, default=None):
        value = getattr(self._adwin_detector, name, default)
        return value() if callable(value) else value

    def _replay_classifier_example(self, sample_index, features, labels):
        score = None
        if self.config.decision_mode == "threshold":
            replay_prediction = self.model.score(features, self.partition)
            score = replay_prediction.combined_scores
            activators_scored = len(replay_prediction.stage1_scores)
            labels_scored = sum(
                len(self.partition[index])
                for index in replay_prediction.gate.gated_clusters
            )
            self._activators_scored += activators_scored
            self._labels_scored += labels_scored
            self._adwin_replayed_activators_scored += activators_scored
            self._adwin_replayed_labels_scored += labels_scored

        training = self.model.train(features, labels, self.partition)
        activator_updates = int(training["activation_model_update_count"])
        label_updates = int(training["model_update_count"])
        self._activators_trained += activator_updates
        self._labels_trained += label_updates
        self._adwin_replayed_activator_updates += activator_updates
        self._adwin_replayed_label_updates += label_updates

        if self.config.decision_mode == "threshold":
            self.threshold_optimizer.observe(score, labels)
        else:
            self.top_h_tracker.update(int(np.sum(labels)), sample_index)

        positive_labels = set(
            int(label) for label in np.flatnonzero(labels)
        )
        self._seen_positive_labels.update(positive_labels)

    def _retrain_after_adwin(
        self, sample_index, loss, before_estimate, after_estimate,
        retained_width,
    ):
        retained = self._trim_adwin_buffer(retained_width)
        old_partition = self.partition

        # First rebuild the label-dependency partition from the complete
        # retained window.  Classifiers are created only after this pass so
        # every final cluster activator can learn every retained example.
        self.partition_manager.retrain_from_window(
            (retained_y, retained_index)
            for retained_index, _retained_x, retained_y in retained
        )
        self.partition_version += 1

        self.model = self._new_model(self.partition)
        self.threshold_optimizer = self._new_threshold_optimizer()
        self.top_h_tracker = self._new_top_h_tracker()
        self._seen_positive_labels = set()
        for retained_index, retained_x, retained_y in retained:
            self._replay_classifier_example(
                retained_index, retained_x, retained_y
            )
        self._initialize_nursery_models()

        replay_size = len(retained)
        partition_changed = not self._same_partition_groups(
            old_partition, self.partition
        )
        self._adwin_drift_count += 1
        self._adwin_retrain_count += 1
        self._adwin_partition_change_count += int(partition_changed)
        if partition_changed:
            self._event_history.append({
                "sample_index": int(sample_index),
                "reason": "adwin_retrain",
            })
        self._adwin_replayed_samples += replay_size
        self._adwin_last_replay_size = replay_size
        self._adwin_last_drift_sample = int(sample_index)
        record = {
            "sample_index": int(sample_index),
            "loss": float(loss),
            "estimate_before": float(before_estimate),
            "estimate_after": float(after_estimate),
            "detected_window_width": int(np.ceil(float(retained_width))),
            "replay_size": int(replay_size),
            "partition_changed": bool(partition_changed),
            "old_partition": [list(part) for part in old_partition],
            "new_partition": [list(part) for part in self.partition],
        }
        self._adwin_history.append(record)

        current_detector = self._adwin_detector
        if hasattr(current_detector, "fresh"):
            self._adwin_detector = current_detector.fresh()
        elif hasattr(current_detector, "reset"):
            current_detector.reset()
        else:
            self._adwin_detector = self._new_adwin_detector()
        self.samples_seen = int(sample_index)

    def _observe_adwin(self, trace, features, labels):
        if self._adwin_detector is None:
            return False

        loss = float(np.mean(trace.prediction != labels))
        self._adwin_last_loss = loss
        self._adwin_buffer.append((
            int(trace.sample_index), features.copy(), labels.copy()
        ))

        before_estimate = float(self._call_adwin("estimation", 0.0))
        before_width = float(self._call_adwin("width", 0.0))
        changed = bool(self._adwin_detector.update(loss))
        if not changed:
            return False

        self._adwin_raw_change_count += 1
        after_estimate = float(self._call_adwin("estimation", 0.0))
        retained_width = self._call_adwin("width", len(self._adwin_buffer))
        # Compare the post-cut mean with the pre-update mean after accounting
        # for the current observation.  Comparing directly with the old mean
        # biases the direction test toward the newest loss value.
        pre_cut_estimate = (
            (before_estimate * before_width + loss) / (before_width + 1.0)
            if before_width > 0.0 else loss
        )
        deterioration = after_estimate > pre_cut_estimate
        if self.config.adwin_deterioration_only and not deterioration:
            self._trim_adwin_buffer(retained_width)
            acknowledge = getattr(
                self._adwin_detector, "acknowledge_change", None
            )
            if callable(acknowledge):
                acknowledge()
            return False

        self._retrain_after_adwin(
            sample_index=trace.sample_index,
            loss=loss,
            before_estimate=before_estimate,
            after_estimate=after_estimate,
            retained_width=retained_width,
        )
        return True

    def learn_one(self, x, y, prediction_trace=None,
                  record_metrics=True):
        features = self._validate_features(x)
        labels = self._validate_labels(y)
        trace = prediction_trace
        if not self._trace_matches(trace, features):
            trace = self.predict_detailed(features)
        if record_metrics:
            self._record_prediction_diagnostics(trace, labels)

        if self._observe_adwin(trace, features, labels):
            return self

        training = self.model.train(features, labels, trace.partition)
        self._activators_trained += int(
            training["activation_model_update_count"]
        )
        self._labels_trained += int(training["model_update_count"])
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
        return self

    def diagnostics(self):
        label_denominator = max(1, self._true_label_count)
        cluster_denominator = max(1, self._true_cluster_count)
        partition_diagnostics = self.partition_manager.diagnostics
        adwin = self._adwin_detector
        adwin_backend = None
        adwin_backend_failures = []
        adwin_width = 0
        adwin_estimation = 0.0
        if adwin is not None:
            backend = getattr(adwin, "backend", adwin.__class__.__name__)
            adwin_backend = backend() if callable(backend) else backend
            failures = getattr(adwin, "backend_failures", ())
            adwin_backend_failures = list(
                failures() if callable(failures) else failures
            )
            adwin_width = int(self._call_adwin("width", 0))
            adwin_estimation = float(self._call_adwin("estimation", 0.0))
        adwin_diagnostics = {
            "enabled": bool(self.config.enable_adwin),
            "backend": adwin_backend,
            "backend_failures": adwin_backend_failures,
            "signal": "prequential_hamming_loss",
            "delta": float(self.config.adwin_delta),
            "clock": int(self.config.adwin_clock),
            "deterioration_only": bool(
                self.config.adwin_deterioration_only
            ),
            "raw_detections": int(self._adwin_raw_change_count),
            "drifts": int(self._adwin_drift_count),
            "retrains": int(self._adwin_retrain_count),
            "classifier_retrains": int(self._adwin_retrain_count),
            "cluster_retrains": int(self._adwin_retrain_count),
            "cluster_partition_changes": int(
                self._adwin_partition_change_count
            ),
            "last_drift_sample": self._adwin_last_drift_sample,
            "last_loss": self._adwin_last_loss,
            "window_width": adwin_width,
            "estimation": adwin_estimation,
            "retrain_window_capacity": int(
                self.config.adwin_retrain_window_size
            ),
            "replay_buffer_size": len(self._adwin_buffer),
            "last_replay_size": int(self._adwin_last_replay_size),
            "replayed_samples": int(self._adwin_replayed_samples),
            "replayed_activators_scored": int(
                self._adwin_replayed_activators_scored
            ),
            "replayed_labels_scored": int(
                self._adwin_replayed_labels_scored
            ),
            "replayed_activator_updates": int(
                self._adwin_replayed_activator_updates
            ),
            "replayed_label_updates": int(
                self._adwin_replayed_label_updates
            ),
            "event_history": list(self._adwin_history),
        }
        diagnostics = {
            "partition": [list(cluster) for cluster in self.partition],
            "partition_changes": int(self.partition_change_count),
            "structural_drifts": int(self.drift_count),
            "adwin_drifts": int(self.adwin_drift_count),
            "adwin": adwin_diagnostics,
            "partition_manager": partition_diagnostics,
            "thresholds": self.threshold_optimizer.diagnostics(),
            "decision": {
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
                "adwin_replayed_samples": int(
                    self._adwin_replayed_samples
                ),
                "adwin_replayed_activators_scored": int(
                    self._adwin_replayed_activators_scored
                ),
                "adwin_replayed_labels_scored": int(
                    self._adwin_replayed_labels_scored
                ),
                "adwin_replayed_activator_updates": int(
                    self._adwin_replayed_activator_updates
                ),
                "adwin_replayed_label_updates": int(
                    self._adwin_replayed_label_updates
                ),
                "flat_scoring_equivalent": int(
                    self._metric_samples * self.n_labels
                ),
                "flat_training_equivalent": int(
                    self.samples_seen * self.n_labels
                ),
            },
            "partition_event_history": list(self._event_history),
        }
        return _json_safe(diagnostics)
