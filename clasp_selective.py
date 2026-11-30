"""CLASP performs selective prediction and training with adaptive label clusters.

This module builds on the two-stage classifier without modifying it.  Every
class subclasses the existing implementation and changes only what prevented
cluster gating from saving work:

1. Singleton bypass.  A singleton cluster has no activator; its label model is
   scored and trained on every row, exactly as in flat binary relevance.
2. Admitted-cluster training.  A label model in a multi-label cluster trains on
   rows where its cluster is truly active or was admitted by the gate, so its
   training rows match the rows it is applied to.
3. Partition-stable scores.  With ``stage_coupling_gamma = 0`` the emitted
   score of an admitted label is its own probability, so the threshold
   calibration history stays valid across partition changes and is kept.
4. Burn-in and warm start.  A cluster whose activator has fewer than
   ``burn_in`` updates is always admitted, and a new activator may start from
   its members' label models.
5. Rare buckets.  Labels left as singletons are merged into buckets whenever
   the expected per-row cost falls, so rarely active labels share one activator.

``CLASP(n_labels)`` uses ``selective_config()``: gamma 0, a gate
threshold of 0.1 without a top-r margin, and full re-clustering every 1000
samples from undecayed co-occurrence statistics.
"""
from dataclasses import replace

import numpy as np

from clasp_hierarchy import TwoStageConfig, TwoStageCLASP
from clasp_label_clusters import LabelClusterManager
from clasp_two_stage import (
    GateSelection,
    OnlineBinaryRelevance,
    OnlineClusterActivation,
    TwoStageLabelClusterModel,
    TwoStagePrediction,
    _as_feature_vector,
    _predict_probability,
    combine_two_stage_scores,
    meta_label_vector,
    normalize_partition,
    positive_label_mask,
)


SELECTIVE_DEFAULTS = {
    "stage_coupling_gamma": 0.0,
    "gate_threshold": 0.1,
    "gate_margin": 0,
    "forced_recluster_interval": 1000,
    "cooccurrence_decay": 0.0,
}


def selective_config(**overrides):
    """Return the TwoStageConfig used by CLASP by default."""
    values = dict(SELECTIVE_DEFAULTS)
    values.update(overrides)
    return TwoStageConfig(**values)


class BypassActivation(OnlineClusterActivation):
    """Cluster activators without models for singleton clusters.

    In a multi-cluster partition a singleton's activation target equals its
    label's own target, so its slot in ``models`` is ``None`` and its score is
    a constant one.  ``update_counts`` records how often each activator has
    been trained, which the gate uses for burn-in.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.models = [
            None if self._bypassed(cluster, self.partition) else model
            for cluster, model in zip(self.partition, self.models)
        ]
        self.update_counts = [0] * len(self.models)

    @staticmethod
    def _bypassed(cluster, partition):
        return len(cluster) == 1 and len(partition) > 1

    def predict_scores(self, x, partition):
        """Return read-only activation scores; bypassed clusters score one."""
        normalized = self._validated_partition(partition)
        if len(normalized) == 1 or all(model is None for model in self.models):
            _as_feature_vector(x, self.n_features)
            return np.ones(len(normalized), dtype=np.float64)
        vector = self.transform_features(x)
        return np.asarray(
            [1.0 if model is None
             else _predict_probability(model, vector, "activation model")
             for model in self.models],
            dtype=np.float64,
        )

    def train(self, x, y, partition):
        """Train every existing activator on the revealed meta-label vector."""
        normalized = self._validated_partition(partition)
        raw = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(raw.size)
        vector = self.transform_features(raw)
        targets = meta_label_vector(y, normalized, self.n_labels)
        updated = []
        for index, (model, target) in enumerate(zip(self.models, targets)):
            if model is None:
                continue
            model.partial_fit(vector, int(target))
            self.update_counts[index] += 1
            updated.append(index)
        timestamp = self.n_training_samples + 1
        if self.feature_scaler is not None:
            self.feature_scaler.update(raw, timestamp)
        self.n_training_samples = timestamp
        return {
            "timestamp": int(timestamp),
            "active_clusters": tuple(
                int(index) for index in np.flatnonzero(targets)
            ),
            "targets": targets,
            "updated_clusters": tuple(updated),
            "model_update_count": len(updated),
        }

    def on_partition_change(self, old_partition, new_partition,
                            warm_start=None):
        """Carry exact cluster models; start the rest fresh or warm."""
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if old_normalized != self.partition:
            raise ValueError("old_partition does not match activation state")
        old = {
            cluster: (model, count)
            for cluster, model, count in zip(
                old_normalized, self.models, self.update_counts
            )
        }
        models, counts = [], []
        for cluster in new_normalized:
            if self._bypassed(cluster, new_normalized):
                models.append(None)
                counts.append(0)
                continue
            model, count = old.get(cluster, (None, 0))
            if model is None:
                model, count = self._new_model(), 0
                start = None if warm_start is None else warm_start(cluster)
                if start is not None:
                    weights, bias = start
                    model.n_features = int(weights.size)
                    model.weights = weights.copy()
                    model.bias = float(bias)
            models.append(model)
            counts.append(count)
        self.partition = new_normalized
        self.models = models
        self.update_counts = counts


class SelectiveStage2(OnlineBinaryRelevance):
    """Label models trained on truly active or gate-admitted clusters.

    Singleton clusters and the flat partition train on every row.
    """

    def train(self, x, y, partition, admitted=()):
        normalized = normalize_partition(partition, self.n_labels)
        raw = _as_feature_vector(x, self.n_features)
        if self.n_features is None:
            self.n_features = int(raw.size)
        vector = self.transform_features(raw)
        positives = positive_label_mask(y, self.n_labels)
        admitted = set(int(index) for index in admitted)
        flat = len(normalized) == 1
        active_clusters = []
        updated_labels = []
        for cluster_index, cluster in enumerate(normalized):
            cluster_labels = np.asarray(cluster, dtype=np.int64)
            cluster_active = bool(np.any(positives[cluster_labels]))
            if cluster_active:
                active_clusters.append(cluster_index)
            if not (flat or len(cluster) == 1 or cluster_active
                    or cluster_index in admitted):
                continue
            for label in cluster:
                self.models[label].partial_fit(vector, int(positives[label]))
                updated_labels.append(label)
        next_timestamp = self.n_training_samples + 1
        if self.feature_scaler is not None:
            self.feature_scaler.update(raw, next_timestamp)
        self.n_training_samples = next_timestamp
        return {
            "active_clusters": tuple(active_clusters),
            "updated_labels": tuple(updated_labels),
            "model_update_count": len(updated_labels),
        }


class SelectiveTwoStageModel(TwoStageLabelClusterModel):
    """Gate multi-label clusters only; singleton labels are always scored.

    ``score`` remembers which clusters it admitted so the following ``train``
    call can train their label models.  That link is transient: it is consumed
    by ``train`` and cleared on every partition change.
    """

    def __init__(self, *args, burn_in=0, warm_start=False,
                 train_on_admitted=True, **kwargs):
        super().__init__(*args, **kwargs)
        if burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        self.burn_in = int(burn_in)
        self.warm_start = bool(warm_start)
        self.train_on_admitted = bool(train_on_admitted)
        self._last_gate = None

    @staticmethod
    def gated_candidates(partition):
        """Cluster indices subject to the gate; the rest are always scored."""
        if len(partition) == 1:
            return (0,)
        return tuple(
            index for index, cluster in enumerate(partition)
            if len(cluster) > 1
        )

    def _select_gate(self, scores, partition):
        if len(partition) == 1:
            return self.gate_tracker.select(scores)
        candidates = self.gated_candidates(partition)
        candidate_set = set(candidates)
        always = [
            index for index in range(len(partition))
            if index not in candidate_set
        ]
        if not candidates:
            return GateSelection(
                gated_clusters=tuple(always),
                threshold_clusters=(),
                top_r_clusters=(),
                r=0,
                threshold=self.gate_tracker.threshold,
                cardinality_mean=0.0,
                cardinality_bound=0.0,
                effective_sample_size=0.0,
            )
        index = np.asarray(candidates, dtype=np.int64)
        selection = self.gate_tracker.select(scores[index])
        gated = set(int(index[position]) for position in selection.gated_clusters)
        if self.burn_in > 0:
            gated.update(
                cluster for cluster in candidates
                if self.activation.update_counts[cluster] < self.burn_in
            )
        return replace(
            selection,
            gated_clusters=tuple(sorted(gated.union(always))),
            threshold_clusters=tuple(
                int(index[position]) for position in selection.threshold_clusters
            ),
            top_r_clusters=tuple(
                int(index[position]) for position in selection.top_r_clusters
            ),
        )

    def score(self, x, partition):
        """Activate clusters and score the labels inside the selected gate."""
        normalized = self._read_partition(partition)
        raw = _as_feature_vector(x, self.n_features)
        activation_scores = self.activation.predict_scores(raw, normalized)
        gate = self._select_gate(activation_scores, normalized)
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
        self._last_gate = (normalized, gate.gated_clusters)
        return TwoStagePrediction(
            stage1_scores=activation_scores,
            gate=gate,
            label_probabilities=probabilities,
            combined_scores=combined,
        )

    def train(self, x, y, partition):
        """Train activators and the label models of active or admitted clusters."""
        normalized = self._read_partition(partition)
        labels = positive_label_mask(y, self.n_labels)
        admitted = ()
        if (self.train_on_admitted and self._last_gate is not None
                and self._last_gate[0] == normalized):
            admitted = self._last_gate[1]
        self._last_gate = None
        activation_update = self.activation.train(x, labels, normalized)
        stage2_update = self.stage2.train(
            x, labels, normalized, admitted=admitted
        )
        active_clusters = activation_update["active_clusters"]
        candidates = self.gated_candidates(normalized)
        if len(normalized) > 1 and not candidates:
            gate_r = 0
        else:
            candidate_set = set(candidates)
            gate_r = self.gate_tracker.update(
                sum(1 for index in active_clusters if index in candidate_set),
                len(candidates),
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

    def _activator_start(self, cluster):
        """Warm start from member label models; both stages share scaling."""
        members = [self.stage2.models[label] for label in cluster]
        members = [
            model for model in members
            if getattr(model, "weights", None) is not None
        ]
        if not members:
            return None
        weights = np.mean([model.weights for model in members], axis=0)
        biases = np.asarray([model.bias for model in members], dtype=np.float64)
        top = biases.max()
        return weights, float(top + np.log(np.sum(np.exp(biases - top))))

    def on_partition_change(self, old_partition, new_partition,
                            moved_labels=None, preserve_gate_history=False):
        """Migrate activators; label models and their scores are unaffected."""
        old_normalized = normalize_partition(old_partition, self.n_labels)
        new_normalized = normalize_partition(new_partition, self.n_labels)
        if old_normalized != self.partition:
            raise ValueError("old_partition does not match model state")
        self.activation.on_partition_change(
            old_normalized,
            new_normalized,
            warm_start=self._activator_start if self.warm_start else None,
        )
        self.partition = new_normalized
        self._last_gate = None
        n_candidates = len(self.gated_candidates(new_normalized))
        if len(new_normalized) > 1 and n_candidates == 0:
            # Nothing is gated; a later partition change re-sizes the tracker.
            pass
        elif preserve_gate_history:
            self.gate_tracker.on_partition_change(n_candidates)
        else:
            self.gate_tracker.reset(n_candidates)
        return ()


class BucketingManager(LabelClusterManager):
    """Merge singleton labels into rare buckets when that lowers expected cost.

    Per-row cost under selective scoring and training: a singleton costs one
    model; a cluster of ``m >= 2`` labels costs one activator plus ``m`` models
    whenever it is admitted.  With ``S`` the summed label frequencies of a
    bucket (an upper bound on how often it is active), adding a label of
    frequency ``p`` pays off when ``2 (S + p) < 1`` for the second member and
    ``S + (m + 1) p < 1`` for later ones.  Labels join rarest first, so
    frequent labels stay singletons.
    """

    def __init__(self, *args, bucket_max=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.bucket_max = int(bucket_max)

    def _label_frequencies(self):
        masses = self.cooccurrence.marginal_mass
        if self._first_sample_index is None or self._last_sample_index is None:
            return np.zeros_like(masses)
        n_samples = self._last_sample_index - self._first_sample_index + 1
        decay = float(self.config.decay_rate)
        if decay == 0.0:
            weight = float(n_samples)
        else:
            beta = 2.0 ** (-decay)
            weight = (1.0 - beta ** n_samples) / (1.0 - beta)
        return np.clip(masses / max(weight, 1e-12), 0.0, 1.0)

    def _cluster_members(self, members):
        parts, backend = super()._cluster_members(members)
        # Local splits keep their own result; only full clusterings bucket.
        if len(tuple(members)) != self.n_labels or self.bucket_max < 2:
            return parts, backend
        frequency = self._label_frequencies()
        singles = sorted(
            (part[0] for part in parts if len(part) == 1),
            key=lambda label: (frequency[label], label),
        )
        merged = [part for part in parts if len(part) > 1]
        bucket, total = [], 0.0
        for label in singles:
            p = float(frequency[label])
            size = len(bucket)
            joins = 0 < size < self.bucket_max and (
                2.0 * (total + p) < 1.0 if size == 1
                else total + (size + 1) * p < 1.0
            )
            if not joins and bucket:
                merged.append(tuple(sorted(bucket)))
                bucket, total = [], 0.0
            bucket.append(label)
            total += p
        if bucket:
            merged.append(tuple(sorted(bucket)))
        merged.sort(key=lambda part: (part[0], len(part), part))
        return merged, backend + "+rare_buckets"


class CLASP(TwoStageCLASP):
    """Streaming two-stage classifier whose label clusters save work.

    The ``predict_detailed(x)`` then ``learn_one(x, y)`` workflow and the diagnostics
    are those of :class:`TwoStageCLASP`.  ``config=None`` selects
    :func:`selective_config`.  ``bucket_max < 2`` disables rare buckets.
    """

    ARCHITECTURE_VERSION = "selective_clasp_v1_bypass_admitted_training_rare_buckets"

    def __init__(self, n_labels, config=None, burn_in=50, warm_start=True,
                 keep_calibration=True, train_on_admitted=True, bucket_max=16,
                 **overrides):
        if config is None:
            config = selective_config()
        # _new_model and _new_partition_manager run inside the base constructor.
        self._selective = {
            "burn_in": int(burn_in),
            "warm_start": bool(warm_start),
            "train_on_admitted": bool(train_on_admitted),
        }
        self._keep_calibration = bool(keep_calibration)
        self._bucket_max = int(bucket_max)
        super().__init__(n_labels, config=config, **overrides)

    def _new_reference_partition_manager(self, partition_config):
        if self._bucket_max < 2:
            return super()._new_reference_partition_manager(partition_config)
        return BucketingManager(
            n_labels=self.n_labels,
            config=partition_config,
            bucket_max=self._bucket_max,
        )

    def _new_model(self, partition):
        activation = BypassActivation(
            n_labels=self.n_labels,
            partition=partition,
            learning_rate=self.config.activation_learning_rate,
            l2=self.config.activation_l2,
            preprocessing=self.config.activation_preprocessing,
            scaler_decay=self.config.activation_scaler_decay,
            scaler_clip=self.config.activation_scaler_clip,
            scaler_floor=self.config.activation_scaler_floor,
        )
        stage2 = SelectiveStage2(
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
        return SelectiveTwoStageModel(
            n_labels=self.n_labels,
            partition=partition,
            gamma=self.config.stage_coupling_gamma,
            gate_threshold=self.config.gate_threshold,
            r_margin=self.config.gate_margin,
            gate_decay=self.config.cooccurrence_decay,
            delta=self.config.confidence,
            activation=activation,
            stage2=stage2,
            **self._selective,
        )

    @staticmethod
    def _evaluated_activator_count(partition):
        """Activators actually evaluated for one row under ``partition``."""
        if len(partition) == 1:
            # The flat anchor returns a constant activation score.
            return 0
        return sum(1 for cluster in partition if len(cluster) > 1)

    def _record_prediction_diagnostics(self, trace, labels):
        super()._record_prediction_diagnostics(trace, labels)
        self._activators_scored += (
            self._evaluated_activator_count(trace.partition)
            - len(trace.stage1_scores)
        )

    def _replay_classifier_example(self, sample_index, features, labels):
        super()._replay_classifier_example(sample_index, features, labels)
        if self.config.decision_mode == "threshold":
            correction = (
                self._evaluated_activator_count(self.partition)
                - len(self.partition)
            )
            self._activators_scored += correction
            self._adwin_replayed_activators_scored += correction

    def _initialize_nursery_models(self):
        # Labels unseen at warm-up are already trained as flat-BR singletons.
        return None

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
        # Scores depend on the partition only through the activation factor,
        # so the calibration history survives exactly when gamma is zero.
        keep_history = (
            self._keep_calibration
            and self.config.stage_coupling_gamma == 0.0
        )
        if self.config.decision_mode == "threshold" and not keep_history:
            self.threshold_optimizer.on_partition_change()
        summary = self._event_summary(event)
        self._event_history.append(summary)
        return summary


SelectiveCLASP = CLASP
