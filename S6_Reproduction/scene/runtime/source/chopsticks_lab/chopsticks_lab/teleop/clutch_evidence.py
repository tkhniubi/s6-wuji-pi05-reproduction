"""Pure recorded hold-to-run audit, independent from the runtime gate."""


def check_clutch_trace(states, events, *, expect_fixture=False):
    """Check all recorded physics ticks; target hold is not a zero-motion claim.

    Caller first validates episode hashes/schema/finite values. An operator
    event at completed step N applies to state N+1, not retrospectively to N.
    """

    events = list(events)
    next_event = 0
    expected_armed = False
    held = False
    hold_target = None
    hold_actual_start = None
    coverage = {name: 0 for name in ("arm", "reanchor", "release", "space_ignored", "r_ignored", "c_repeat_ignored")}
    state_count = armed_count = held_target_states = 0
    max_measured_motion_while_held = 0.
    previous_step = 0
    for row in states:
        step = row["sim_step"]
        if row.get("require_clutch") is not True or type(row.get("clutch_held")) is not bool:
            raise ValueError("trace is missing required-clutch state metadata")
        if step != previous_step + 1:
            raise ValueError("clutch audit requires every physical tick from step 1")
        previous_step = step
        while next_event < len(events) and events[next_event]["sim_step"] < step:
            event = events[next_event]
            next_event += 1
            payload = event.get("payload", {})
            command = payload.get("command")
            key = payload.get("key")
            if "clutch_held" in payload:
                held = payload["clutch_held"]
            if command in ("arm", "reanchor") and payload.get("accepted"):
                if not held:
                    raise ValueError("accepted arm/reanchor occurred without held clutch")
                expected_armed = True
                hold_target = hold_actual_start = None
                coverage[command] += 1
            elif command == "pause":
                expected_armed = False
                hold_target = payload["q_cmd_at_event"]
                hold_actual_start = None
                if key == "C" and payload.get("edge") == "release":
                    coverage["release"] += 1
                    if held:
                        raise ValueError("C release retained held=True")
            elif command == "ignore":
                name = {"SPACE": "space_ignored", "R": "r_ignored", "C": "c_repeat_ignored"}.get(key)
                if name:
                    coverage[name] += 1
            if event["event"] == "fault":
                expected_armed = False
                if payload.get("reason") in ("window_focus_lost", "simulation_paused"):
                    held = False
        if row["clutch_held"] != held:
            raise ValueError(f"clutch held state disagrees with events at {step}")
        if row["armed"] != expected_armed or (row["armed"] and not held):
            raise ValueError(f"armed state bypasses clutch/events at {step}")
        if hold_target is not None:
            if row["q_cmd"] != hold_target:
                raise ValueError(f"joint target changed after pause/release at {step}")
            held_target_states += 1
            if hold_actual_start is None:
                hold_actual_start = row["q_actual"]
            max_measured_motion_while_held = max(max_measured_motion_while_held,
                max(abs(a-b) for a, b in zip(row["q_actual"], hold_actual_start)))
        state_count += 1
        armed_count += row["armed"]
    if not state_count or not armed_count or not held_target_states or not coverage["arm"] or not coverage["release"]:
        raise ValueError("trace lacks active control and a measured released-target hold interval")
    if expect_fixture and not all(coverage.values()):
        raise ValueError(f"fixture branch coverage missing: {coverage}")
    return {"status": "CLUTCH_RECORDED_TARGET_GATING_PASS", "physics_state_records": state_count,
        "armed_state_records": armed_count, "all_armed_require_clutch_held": True,
        "post_pause_release_targets_exactly_held": True, "held_target_state_records": held_target_states,
        "event_coverage": coverage, "max_actual_joint_motion_in_held_intervals_rad": max_measured_motion_while_held,
        "physical_instantaneous_stop_verified": False, "gui_key_delivery_verified": False,
        "real_operator_verified": False, "real_hardware_verified": False, "grasp_verified": False}
