"""Compact, CSV-safe diagnostics for two-stage prequential experiments."""


def compact_model_diagnostics(model, injected_drift_sample=None):
    diagnostics = model.diagnostics()
    partition = diagnostics["partition_manager"]
    fire_counts = partition.get("trigger_fire_counts", {})
    noop_counts = partition.get("noop_recluster_counts", {})
    global_trigger = partition.get("global_trigger", {})
    cohesion = list(partition.get("cohesion_triggers", {}).values())
    events = diagnostics.get("partition_event_history", [])
    fire_history = partition.get("trigger_fire_history", [])
    adwin = diagnostics.get("adwin", {})
    adwin_events = adwin.get("event_history", [])
    adwin_retrains = int(adwin.get("retrains", 0))
    adwin_response_scope = str(
        adwin.get("response_scope", "unknown")
    )
    legacy_adwin_scope = adwin_response_scope in {"", "unknown", "None"}
    adwin_classifier_retrains = int(
        adwin.get("classifier_retrains", adwin_retrains)
    )
    adwin_decision_state_retrains = int(
        adwin.get(
            "decision_state_retrains", adwin_classifier_retrains
        )
    )
    adwin_cluster_retrains = int(
        adwin.get(
            "cluster_retrains",
            adwin_retrains if legacy_adwin_scope else 0,
        )
    )

    disarmed = [
        trigger for trigger in cohesion if not trigger.get("armed", False)
    ]
    disarmed_samples = [
        int(trigger.get("disarmed_samples") or 0) for trigger in disarmed
    ]
    event_timeline = ";".join(
        "%s:%s" % (event.get("sample_index"), event.get("reason"))
        for event in events
    )
    trigger_timeline = ";".join(
        "%s:%s:%s" % (
            event.get("sample_index"),
            event.get("reason"),
            "changed" if event.get("changed") else "noop",
        )
        for event in fire_history
    )

    result = {
        "partition_change_count": int(
            diagnostics.get("partition_changes", 0)
        ),
        "structural_drift_count": int(
            diagnostics.get("structural_drifts", 0)
        ),
        "trigger_fire_total": int(sum(fire_counts.values())),
        "trigger_fire_cohesion": int(fire_counts.get("cohesion", 0)),
        "trigger_fire_global": int(
            fire_counts.get("global_fitness", 0)
        ),
        "trigger_fire_forced": int(
            fire_counts.get("forced_interval", 0)
        ),
        "noop_recluster_total": int(sum(noop_counts.values())),
        "trigger_warning_count": len(partition.get("warning_messages", [])),
        "global_trigger_armed_final": bool(
            global_trigger.get("armed", False)
        ),
        "global_trigger_disarmed_samples_final": int(
            global_trigger.get("disarmed_samples") or 0
        ),
        "cohesion_trigger_count_final": len(cohesion),
        "cohesion_disarmed_count_final": len(disarmed),
        "cohesion_max_disarmed_samples_final": max(
            disarmed_samples or [0]
        ),
        "final_cluster_count": len(diagnostics.get("partition", [])),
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
        "adwin_raw_detection_count": int(
            adwin.get("raw_detections", 0)
        ),
        "adwin_retrain_count": adwin_retrains,
        "adwin_response_scope": adwin_response_scope,
        "adwin_classifier_retrain_count": adwin_classifier_retrains,
        "adwin_decision_state_retrain_count": (
            adwin_decision_state_retrains
        ),
        "adwin_cluster_retrain_count": adwin_cluster_retrains,
        "adwin_cluster_partition_change_count": int(
            adwin.get("cluster_partition_changes", 0)
        ),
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
            "%s:%s" % (
                event.get("sample_index"), event.get("replay_size")
            )
            for event in adwin_events
        ),
        "adwin_response_timeline": ";".join(
            "%s:%s:%s" % (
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
            # Never mislabel a later retained event as the first fire.
            first = None
            delay_exact = False
            delay_source = "unavailable_truncated_history"
        else:
            subsequent = [
                event for event in fire_history
                if int(event.get("sample_index", -1)) >= sample
            ]
            first = subsequent[0] if subsequent else None
            delay_exact = True
            delay_source = "complete_history"
        first_sample = (
            None if first is None else int(first["sample_index"])
        )
        result.update({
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
        })
    return result
