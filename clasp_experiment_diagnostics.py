"""Compact, CSV-safe diagnostics for Lean CLASP v2 prequential experiments."""

from __future__ import annotations

from typing import Any, Dict, Optional


def compact_model_diagnostics(
    model: Any,
    injected_drift_sample: Optional[int] = None,
) -> Dict[str, Any]:
    """Flatten CLASP diagnostics into a CSV-safe dictionary."""
    diagnostics = model.diagnostics()
    partition = diagnostics.get("partition_manager", {})
    fire_counts = partition.get("trigger_fire_counts", {})
    noop_counts = partition.get("noop_recluster_counts", {})
    events = diagnostics.get("partition_event_history", [])
    fire_history = partition.get("trigger_fire_history", [])
    adwin = diagnostics.get("adwin", {})
    adwin_events = adwin.get("event_history", [])
    v2 = diagnostics.get("v2", {})
    error = diagnostics.get("error_decomposition", {})

    event_timeline = ";".join(
        "%s:%s" % (event.get("sample_index"), event.get("reason"))
        for event in events
    )
    trigger_timeline = ";".join(
        "%s:%s:%s"
        % (
            event.get("sample_index"),
            event.get("reason"),
            "changed" if event.get("changed") else "noop",
        )
        for event in fire_history
    )

    result: Dict[str, Any] = {
        "partition_change_count": int(diagnostics.get("partition_changes", 0)),
        "structural_drift_count": int(diagnostics.get("structural_drifts", 0)),
        "trigger_fire_total": int(sum(fire_counts.values())),
        "trigger_fire_initial": int(fire_counts.get("initial", 0)),
        "trigger_fire_global": int(fire_counts.get("global", 0)),
        "trigger_fire_followup": int(fire_counts.get("followup", 0)),
        "trigger_fire_periodic": int(fire_counts.get("periodic", 0)),
        "trigger_fire_local": int(fire_counts.get("local", 0)),
        "noop_recluster_total": int(sum(noop_counts.values())),
        "final_cluster_count": len(diagnostics.get("partition", [])),
        "n_communities_final": int(v2.get("n_communities_final", 0)),
        "n_buckets_final": int(v2.get("n_buckets_final", 0)),
        "n_singletons_final": int(v2.get("n_singletons_final", 0)),
        "n_dormant_final": int(v2.get("n_dormant_final", 0)),
        "sparse_cooc_edges_final": int(v2.get("sparse_cooc_edges_final", 0)),
        "t_init": v2.get("t_init"),
        "pct_stream_partitioned": float(v2.get("pct_stream_partitioned", 0.0)),
        "pct_stream_gated": float(v2.get("pct_stream_gated", 0.0)),
        "gating_enabled_final": bool(v2.get("gating_enabled_final", False)),
        "use_diag_quad": bool(v2.get("use_diag_quad", False)),
        "fm_rank_final": int(v2.get("fm_rank", 0)),
        "mean_beta_fm": float(v2.get("mean_beta_fm", 0.0)),
        "final_r_t": int(v2.get("final_r_t", 0)),
        "unique_topr_per_step": float(v2.get("unique_topr_per_step", 0.0)),
        "kappa_adm_final": float(v2.get("kappa_adm_final", 1.5)),
        "gate_recall_cluster": float(error.get("gate_recall_cluster", 1.0)),
        "gate_recall_label": float(error.get("gate_recall_label", 1.0)),
        "mean_step_ms": float(v2.get("mean_step_ms", 0.0)),
        "p99_step_ms": float(v2.get("p99_step_ms", 0.0)),
        "max_step_ms": float(v2.get("max_step_ms", 0.0)),
        "first_recorded_partition_change_sample": (
            None if not events else int(events[0]["sample_index"])
        ),
        "last_partition_change_sample": (
            None if not events else int(events[-1]["sample_index"])
        ),
        "partition_event_history_truncated": (
            int(diagnostics.get("partition_changes", 0)) > len(events)
        ),
        "partition_event_timeline": event_timeline,
        "trigger_fire_history_truncated": bool(
            partition.get("trigger_fire_history_truncated", False)
        ),
        "trigger_fire_timeline": trigger_timeline,
        "adwin_enabled": bool(adwin.get("enabled", False)),
        "adwin_backend": adwin.get("backend"),
        "adwin_drift_count": int(adwin.get("drifts", 0)),
        "local_drift_resets": int(adwin.get("local_resets", 0)),
        "global_drift_resets": int(adwin.get("global_resets", 0)),
        "drift_clusters_reset_total": int(
            adwin.get("clusters_reset_total", 0)
        ),
        "adwin_retrain_count": int(adwin.get("retrains", 0)),
        "adwin_response_scope": str(adwin.get("response_scope", "unknown")),
        "adwin_last_drift_sample": adwin.get("last_drift_sample"),
        "adwin_replayed_samples": int(adwin.get("replayed_samples", 0)),
        "adwin_replayed_activators_scored": int(
            adwin.get("replayed_activators_scored", 0)
        ),
        "adwin_replayed_labels_scored": int(
            adwin.get("replayed_labels_scored", 0)
        ),
        "adwin_last_replay_size": int(adwin.get("last_replay_size", 0)),
        "adwin_window_width_final": int(adwin.get("window_width", 0)),
        "adwin_error_mean_final": float(adwin.get("estimation", 0.0)),
        "adwin_drift_timeline": ";".join(
            "%s:%s" % (event.get("sample_index"), event.get("replay_size"))
            for event in adwin_events
        ),
        "adwin_response_timeline": ";".join(
            "%s:%s:%s"
            % (
                event.get("sample_index"),
                event.get("response_scope", "unknown"),
                event.get("replay_size"),
            )
            for event in adwin_events
        ),
        "adwin_event_history_truncated": (
            int(adwin.get("drifts", 0)) > len(adwin_events)
        ),
    }

    if injected_drift_sample is not None:
        sample = int(injected_drift_sample)
        if sample < 1 or sample != injected_drift_sample:
            raise ValueError("injected_drift_sample must be a positive integer")
        watch = partition.get("trigger_watch", {})
        watch_start = watch.get("start_sample")
        if watch_start == sample:
            first = watch.get("first_fire")
            delay_exact = True
            delay_source = "persistent_watch"
        elif partition.get("trigger_fire_history_truncated", False):
            first = None
            delay_exact = False
            delay_source = "unavailable_truncated_history"
        else:
            subsequent = [
                event
                for event in fire_history
                if int(event.get("sample_index", -1)) >= sample
            ]
            first = subsequent[0] if subsequent else None
            delay_exact = True
            delay_source = "complete_history"
        first_sample = (
            None if first is None else int(first["sample_index"])
        )
        result.update(
            {
                "injected_drift_sample": sample,
                "first_trigger_fire_after_drift_sample": first_sample,
                "trigger_time_to_fire_after_drift": (
                    None if first_sample is None else first_sample - sample
                ),
                "trigger_time_to_fire_exact": delay_exact,
                "trigger_time_to_fire_source": delay_source,
                "first_trigger_reason_after_drift": (
                    None if first is None else str(first.get("reason"))
                ),
                "first_trigger_changed_partition_after_drift": (
                    None if first is None else bool(first.get("changed"))
                ),
            }
        )
    return result


__all__ = ["compact_model_diagnostics"]
