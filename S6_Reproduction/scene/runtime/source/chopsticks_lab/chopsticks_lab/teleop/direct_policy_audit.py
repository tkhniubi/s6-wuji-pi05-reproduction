"""Terminal-only, independent evidence checks for the direct pen experiment.

The policy must never consume this evaluator's records during an episode.
``audit_trace`` recomputes thresholds from measured state, ignoring online pass
flags. ``audit_episode`` refuses to read an evaluation directory until a result
file exists. These are simulation evidence checks, NOT hardware certification
or proof of policy model identity / absence of privileged information access.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .direct_policy_contract import DirectPolicyCommandError, validate_command
from .direct_policy_privileged import (
    PrivilegedStateError, TILT_JOINT_NAMES, moving_palm_support, validate_tilt_targets,
)


MAX_RECORDS = 100_000
MAX_LINE_BYTES = 64 * 1024
MAX_TRACE_BYTES = 64 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
TIME_TOLERANCE_S = 1e-9
ANGLE_TOLERANCE_RAD = 1e-9


class DirectPolicyAuditError(ValueError):
    """Missing terminal evidence, malformed records or exceeded read budget."""


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DirectPolicyAuditError(f"{label}: expected finite number, not bool")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise DirectPolicyAuditError(f"{label}: nonfinite number") from exc
    if not math.isfinite(result):
        raise DirectPolicyAuditError(f"{label}: nonfinite number")
    return result


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise DirectPolicyAuditError(f"{label}: expected {size} values")
    return [_number(item, label) for item in value]


def _integer(value, label):
    if type(value) is not int or value < 0:
        raise DirectPolicyAuditError(f"{label}: expected nonnegative integer")
    return value


def _norm(values):
    return math.hypot(*values)


def audit_trace(rows, dt, *, base_mode="fixed"):
    """Recompute continuous physical holding/rotation, never trusting flags.

    Every physics step, starting at one, must have one record. A missing or bad
    record interrupts continuity and invalidates an overall PASS even if other
    records cross a threshold. Root motion thresholds correspond to the fixed
    palm experiment. The opt-in ``tilt-stage`` path instead checks pen motion
    relative to the measured r_mount link and additionally requires a stationary
    platform for settled holds. Palm support alone is not an active grasp.
    """
    if base_mode not in ("fixed", "tilt-stage"):
        raise DirectPolicyAuditError("base_mode must be fixed or tilt-stage")
    dt = _number(dt, "dt")
    if dt <= 0:
        raise DirectPolicyAuditError("dt must be positive")
    issues, issue_count = [], 0

    def issue(message):
        nonlocal issue_count
        issue_count += 1
        if len(issues) < 64:
            issues.append(message)

    records = valid_records = supported_records = settled_records = 0
    stable_ticks = final_ticks = best_stable_ticks = best_final_ticks = 0
    supported_ticks = best_supported_ticks = 0
    baseline_angle = baseline_step = None
    max_rotation = 0.
    diagnostic_axis_baseline = diagnostic_axis_baseline_step = None
    diagnostic_max_axis_change = diagnostic_max_out_of_plane_tilt = 0.
    max_root_drift = max_root_angle = 0.
    max_floor_force = 0.
    nonsettled_reasons = {}
    platform_stationary_records = 0
    max_base_positions = {name: 0. for name in TILT_JOINT_NAMES}
    max_base_velocities = {name: 0. for name in TILT_JOINT_NAMES}
    for index, row in enumerate(rows, start=1):
        records = index
        if index > MAX_RECORDS:
            raise DirectPolicyAuditError("physics record budget exceeded")
        try:
            if not isinstance(row, dict):
                raise DirectPolicyAuditError("row must be an object")
            step = _integer(row["physics_step"], "physics_step")
            if step != index:
                raise DirectPolicyAuditError(f"nonconsecutive physics_step: expected {index}, got {step}")
            sim_time = _number(row["sim_time_s"], "sim_time_s")
            if not math.isclose(sim_time, step*dt, rel_tol=0, abs_tol=TIME_TOLERANCE_S):
                raise DirectPolicyAuditError("sim_time_s disagrees with exact physics step")
            state = _vector(row["pen_link_state_w"] if base_mode == "tilt-stage" else row["pen_state_w"],
                            13, "pen_link_state_w" if base_mode == "tilt-stage" else "pen_state_w")
            axis = None if base_mode == "tilt-stage" else _vector(row["pen_axis_w"], 3, "pen_axis_w")
            _vector(row["joint_pos"], 20, "joint_pos")
            # Current traces have positions but not full-rate hand velocities.
            # Validate them if a future trace supplies them; do not invent them.
            if "joint_vel" in row or base_mode == "tilt-stage":
                _vector(row["joint_vel"], 20, "joint_vel")
            if abs(_norm(state[3:7])-1.) > 1e-3 or axis is not None and abs(_norm(axis)-1.) > 1e-3:
                raise DirectPolicyAuditError("pen quaternion or axis is not unit length")
            w, x, y, z = state[3:7]
            expected_axis = [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
            if axis is not None and max(abs(a-b) for a, b in zip(axis, expected_axis)) > 1e-3:
                raise DirectPolicyAuditError("pen_axis_w disagrees with measured quaternion")
            hand_force = _number(row["hand_contact_force_norm_sum_n"], "hand force")
            floor_force = _number(row["floor_contact_n"], "floor force")
            root_drift = _number(row["root_drift_m"], "root translation drift")
            root_angle = _number(row["root_rotation_drift_rad"], "root rotation drift")
            if min(hand_force, floor_force, root_drift, root_angle) < 0:
                raise DirectPolicyAuditError("force norms and root drift magnitudes must be nonnegative")
            if "finite" in row and row["finite"] is not True:
                raise DirectPolicyAuditError("runtime marked physical state invalid")
            if base_mode == "tilt-stage":
                mount = _vector(row["mount_link_state_w"], 13, "mount_link_state_w")
                moving = moving_palm_support(state, mount,
                    hand_contact_force_norm_sum_n=hand_force, floor_contact_n=floor_force)
                axis = moving["relative"]["long_axis"]
                for field, maxima, bound in (("base_joint_pos_rad", max_base_positions, .155),
                                              ("base_joint_vel_rad_s", max_base_velocities, .25)):
                    values = row[field]
                    if not isinstance(values, dict) or set(values) != set(TILT_JOINT_NAMES):
                        raise DirectPolicyAuditError(f"{field}: must contain exactly base_roll and base_pitch")
                    for name, value in values.items():
                        value = abs(_number(value, f"{field}.{name}"))
                        maxima[name] = max(maxima[name], value)
                        if value > bound:
                            raise DirectPolicyAuditError(f"{field}.{name}: measured platform bound {bound} exceeded")
        except (KeyError, DirectPolicyAuditError, PrivilegedStateError) as exc:
            issue(f"row {index}: {exc}")
            stable_ticks = final_ticks = supported_ticks = 0
            baseline_angle = baseline_step = None
            continue
        valid_records += 1
        max_root_drift = max(max_root_drift, root_drift)
        max_root_angle = max(max_root_angle, root_angle)
        max_floor_force = max(max_floor_force, floor_force)
        if base_mode == "fixed":
            supported = bool(state[2] > .39 and abs(state[0]) < .18 and -.04 < state[1] < .30
                             and hand_force > .015 and floor_force < .001
                             and root_drift < 1e-4 and root_angle < .002)
            settled = bool(supported and _norm(state[7:10]) < .03 and _norm(state[10:13]) < .5)
            reason_checks = (
                ("height", state[2] <= .39), ("x_extent", abs(state[0]) >= .18),
                ("y_extent", not -.04 < state[1] < .30), ("hand_contact", hand_force <= .015),
                ("floor_contact", floor_force >= .001), ("root_translation", root_drift >= 1e-4),
                ("root_rotation", root_angle >= .002), ("linear_speed", _norm(state[7:10]) >= .03),
                ("angular_speed", _norm(state[10:13]) >= .5),
            )
        else:
            # root_drift refers to the FIXED platform base, never the movable
            # r_mount link. Shared rigid-body motion cannot become pen rotation.
            fixed_platform = root_drift < 1e-4 and root_angle < .002
            supported = bool(moving["supported"] and fixed_platform)
            settled = bool(moving["settled_with_stationary_platform"] and fixed_platform)
            platform_stationary_records += int(moving["platform_stationary"])
            reason_checks = [(reason, True) for reason in moving["settled_reasons"]
                             + moving["platform_stationary_reasons"]]
            reason_checks += [("root_translation", root_drift >= 1e-4), ("root_rotation", root_angle >= .002)]
        for reason, failed in reason_checks:
            if failed:
                nonsettled_reasons[reason] = nonsettled_reasons.get(reason, 0)+1
        supported_records += int(supported)
        settled_records += int(settled)
        supported_ticks = supported_ticks+1 if supported else 0
        best_supported_ticks = max(best_supported_ticks, supported_ticks)
        stable_ticks = stable_ticks+1 if settled else 0
        best_stable_ticks = max(best_stable_ticks, stable_ticks)
        projection = math.hypot(axis[0], axis[1])
        angle = math.atan2(axis[1], axis[0])
        # Motion diagnostics intentionally do NOT gate on five-second stability.
        # They cannot satisfy or modify either task acceptance stage below.
        if supported:
            diagnostic_max_out_of_plane_tilt = max(
                diagnostic_max_out_of_plane_tilt,
                abs(math.asin(max(-1., min(1., axis[2]/_norm(axis))))))
            if projection > .5:
                if diagnostic_axis_baseline is None:
                    diagnostic_axis_baseline, diagnostic_axis_baseline_step = angle, step
                diagnostic_change = abs(math.atan2(
                    math.sin(angle-diagnostic_axis_baseline),
                    math.cos(angle-diagnostic_axis_baseline)))
                diagnostic_max_axis_change = max(diagnostic_max_axis_change, diagnostic_change)
        if (baseline_angle is None and stable_ticks*dt + TIME_TOLERANCE_S >= 5.
                and projection > .5):
            baseline_angle, baseline_step = angle, step
        rotation = (0. if baseline_angle is None else
                    abs(math.atan2(math.sin(angle-baseline_angle), math.cos(angle-baseline_angle))))
        if projection > .5 and supported:
            max_rotation = max(max_rotation, rotation)
        rotated = bool(baseline_angle is not None and projection > .5 and settled
                       and rotation + ANGLE_TOLERANCE_RAD >= math.pi/6)
        final_ticks = final_ticks+1 if rotated else 0
        best_final_ticks = max(best_final_ticks, final_ticks)
    if not records:
        issue("empty physics trace")
    integrity = "PASS" if not issue_count else "FAIL"
    stable_pass = best_stable_ticks*dt + TIME_TOLERANCE_S >= 5.
    task_pass = best_final_ticks*dt + TIME_TOLERANCE_S >= 2.
    return dict(
        format="chopsticks.direct_policy_trace_audit.v1", scope="SIMULATION_TRACE_ONLY",
        base_mode=base_mode,
        acceptance_reference=("FIXED_WORLD_XY" if base_mode == "fixed" else
                              "MOVING_PALM_XY_WITH_STATIONARY_PLATFORM"),
        trace_integrity=integrity, integrity_issues=issues, integrity_issue_count=issue_count,
        records=records, valid_records=valid_records, measured_physics_seconds=valid_records*dt,
        supported_records=supported_records, settled_records=settled_records,
        best_hand_supported_duration_s=best_supported_ticks*dt,
        nonsettled_reason_counts=nonsettled_reasons,
        best_stable_hold_s=best_stable_ticks*dt, max_rotation_deg=math.degrees(max_rotation),
        best_final_hold_s=best_final_ticks*dt, baseline_physics_step=baseline_step,
        diagnostic_axis_baseline_physics_step=diagnostic_axis_baseline_step,
        diagnostic_max_supported_axis_change_deg=math.degrees(diagnostic_max_axis_change),
        diagnostic_max_supported_out_of_plane_tilt_deg=math.degrees(diagnostic_max_out_of_plane_tilt),
        max_root_translation_drift_m=max_root_drift, max_root_rotation_drift_rad=max_root_angle,
        max_floor_contact_n=max_floor_force,
        platform_stationary_records=platform_stationary_records if base_mode == "tilt-stage" else None,
        max_base_joint_position_abs_rad=max_base_positions if base_mode == "tilt-stage" else None,
        max_base_joint_velocity_abs_rad_s=max_base_velocities if base_mode == "tilt-stage" else None,
        stable_hand_supported_hold_5s=("NOT_VERIFIED" if issue_count else "PASS" if stable_pass else "NOT_ACHIEVED"),
        pen_reorientation_30deg_and_hold_2s=("NOT_VERIFIED" if issue_count else "PASS" if task_pass else "NOT_ACHIEVED"),
        task_result="NOT_VERIFIED" if issue_count else "PASS" if task_pass else "NOT_ACHIEVED",
        controller_quality="NOT_VERIFIED", hardware_safety="NOT_VERIFIED",
        caveats=["Thresholds recomputed from recorded simulation state, not authenticated sensor data.",
                 "Hand-supported hold does not prove active gripping or table pickup.",
                 ("Full-rate hand velocities and root quaternion are not recorded in legacy fixed traces."
                  if base_mode == "fixed" else
                  "Tilt acceptance uses measured pen/mount LINK-origin state, relative motion, stationary mount thresholds .002m/s and .02rad/s, and fixed platform-base drift checks."),
                 "Trace cannot prove model identity or that policy avoided privileged observations.",
                 "Diagnostic supported-axis change uses the first supported valid XY axis, not a five-second stable baseline; it is NOT stable-hold or 30-degree task acceptance.",
                 "Diagnostic planar change is a shortest-angle maximum (0..180 degrees), not accumulated revolutions; out-of-plane tilt is reported separately."])


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DirectPolicyAuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise DirectPolicyAuditError(f"nonfinite JSON constant: {value}")


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DirectPolicyAuditError(f"invalid JSON: {exc}") from exc


def _read_json(path):
    with path.open("rb") as file:
        raw = file.read(MAX_JSON_BYTES+1)
    if len(raw) > MAX_JSON_BYTES:
        raise DirectPolicyAuditError(f"JSON byte budget exceeded: {path.name}")
    result = _json(raw)
    if not isinstance(result, dict):
        raise DirectPolicyAuditError(f"JSON root must be object: {path.name}")
    return result


def _read_rows(path):
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise DirectPolicyAuditError(f"trace byte budget exceeded: {path.name}")
    with path.open("rb") as file:
        for index in range(MAX_RECORDS+1):
            raw = file.readline(MAX_LINE_BYTES+1)
            if not raw:
                return
            if len(raw) > MAX_LINE_BYTES or index == MAX_RECORDS:
                raise DirectPolicyAuditError("trace line/record budget exceeded")
            yield _json(raw)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root, value):
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (root/path).resolve()
    if not path.is_relative_to(root):
        raise DirectPolicyAuditError("evidence path escapes episode directory")
    return path


def audit_episode(root):
    """Audit only a stopped episode, including counts and available file hashes.

    A terminal marker is an operational boundary, not an adversarial security
    boundary. This function never starts/stops a simulator or changes files.
    """
    root = Path(root).resolve()
    terminal = root/"result.json"
    # This guard MUST run before accessing any evaluation file or directory.
    if not terminal.is_file():
        raise DirectPolicyAuditError("episode still active or incomplete: result.json required before evaluation access")
    result = _read_json(terminal)
    manifest = _read_json(root/"manifest.json")
    dt = _number(manifest["dt_s"], "manifest dt_s")
    base_mode = manifest.get("base_mode", "fixed")
    audit = audit_trace(_read_rows(_inside(root, "evaluation/physics.jsonl")), dt, base_mode=base_mode)
    issues = list(audit["integrity_issues"])

    def issue(message):
        issues.append(message)

    if result.get("episode_id") != manifest.get("episode_id") or not manifest.get("episode_id"):
        issue("terminal/manifest episode ID mismatch")
    if result.get("base_mode", "fixed") != base_mode:
        issue("terminal/manifest base mode mismatch")
    if (result.get("hardware_commands") != 0 or type(result.get("hardware_commands")) is not int
            or result.get("runtime_object_pose_writes") != 0
            or type(result.get("runtime_object_pose_writes")) is not int):
        issue("hardware commands/object pose writes not explicitly zero")
    if result.get("rl_training") is not False or manifest.get("trained_policy") is not False:
        issue("direct-policy no-training declaration missing or inconsistent")
    if result.get("stop_reason") in ("runtime_error", "rejected_command"):
        issue(f"episode terminated abnormally: {result['stop_reason']}")
    if not math.isclose(_number(result["sim_time_s"], "result sim time"), audit["records"]*dt,
                        rel_tol=0, abs_tol=TIME_TOLERANCE_S):
        issue("terminal physics duration disagrees with trace coverage")
    if audit["records"]*dt > _number(manifest["max_sim_seconds"], "max sim seconds") + TIME_TOLERANCE_S:
        issue("episode exceeded simulation time budget")
    actions = list(_read_rows(root/"actions.jsonl"))
    decisions = _integer(result["decisions_executed"], "decisions_executed")
    if len(actions) != decisions:
        issue("action records do not match completed decision count")
    if decisions > _integer(manifest["max_decisions"], "max decisions"):
        issue("episode exceeded decision budget")
    command_ids, image_count = set(), 0
    counted_action_steps = 0
    for index, action in enumerate(actions):
        if action.get("observation_id") != index:
            issue(f"action {index}: observation order mismatch")
        observation_path = root/f"observations/{index:04d}.json"
        command_path = root/f"commands/{index:04d}.json"
        observation, command = _read_json(observation_path), _read_json(command_path)
        next_observation = _read_json(root/f"observations/{index+1:04d}.json")
        if action.get("observation_sha256") != _hash(observation_path):
            issue(f"action {index}: observation hash mismatch")
        if action.get("command_sha256") != _hash(command_path) or action.get("command") != command:
            issue(f"action {index}: command hash/content mismatch")
        if command.get("command_id") in command_ids or not isinstance(command.get("command_id"), str):
            issue(f"action {index}: command ID missing or replayed")
        else:
            command_ids.add(command["command_id"])
        for document in (observation, command):
            if document.get("episode_id") != manifest["episode_id"] or document.get("observation_id") != index:
                issue(f"action {index}: observation/command context mismatch")
        if action.get("start_physics_step") != counted_action_steps:
            issue(f"action {index}: start physics step disagrees with previous action")
        if observation.get("physics_step") != counted_action_steps:
            issue(f"action {index}: observation physics step disagrees with action start")
        for picture in observation.get("images", []):
            path = _inside(root, picture["path"])
            if picture.get("sha256") != _hash(path):
                issue(f"action {index}: image hash mismatch")
            image_count += 1
        if not observation.get("images"):
            issue(f"action {index}: no observation images")
        requested_steps = _integer(command["steps"], "command steps")
        if not 1 <= requested_steps <= 60:
            issue(f"action {index}: command step bound exceeded")
        try:
            names = list(observation["drive_targets_rad"])
            validate_command(command_path.read_bytes(), episode_id=manifest["episode_id"],
                             observation_id=index, joint_names=names,
                             current_targets=list(observation["drive_targets_rad"].values()),
                             limits=observation["joint_limits_rad"], dt=dt,
                             remaining_steps=observation["remaining_physics_steps"])
            if base_mode == "tilt-stage":
                if observation.get("base_mode") != base_mode:
                    issue(f"action {index}: observation base mode mismatch")
                validate_tilt_targets({name: value for name, value in command["targets_rad"].items()
                                       if name in TILT_JOINT_NAMES},
                    current_targets_rad={name: observation["drive_targets_rad"][name] for name in TILT_JOINT_NAMES},
                    steps=command["steps"], dt=dt)
            elif any(name in names for name in TILT_JOINT_NAMES):
                issue(f"action {index}: tilt joint targets included in fixed-base episode")
        except (KeyError, TypeError, DirectPolicyCommandError, PrivilegedStateError) as exc:
            issue(f"action {index}: command contract not reproduced: {exc}")
        ack = next_observation.get("last_action")
        if not isinstance(ack, dict) or ack.get("command_id") != command.get("command_id"):
            issue(f"action {index}: missing or mismatched next-observation ACK")
            actual_steps = requested_steps
        else:
            actual_steps = _integer(ack.get("actual_physics_steps"), "actual physics steps")
            if not 1 <= actual_steps <= requested_steps:
                issue(f"action {index}: actual executed step count exceeds command")
        counted_action_steps += actual_steps
        if next_observation.get("physics_step") != counted_action_steps:
            issue(f"action {index}: next observation does not cover ACKed steps")
    if counted_action_steps != audit["records"]:
        issue("physics trace coverage differs from ACKed action steps")
    final_image_count = 0
    final_observation = _read_json(root/f"observations/{decisions:04d}.json")
    if (final_observation.get("episode_id") != manifest["episode_id"]
            or final_observation.get("observation_id") != decisions):
        issue("final observation context mismatch")
    for picture in final_observation.get("images", []):
        if picture.get("sha256") != _hash(_inside(root, picture["path"])):
            issue("final observation image hash mismatch")
        final_image_count += 1
    if not final_image_count:
        issue("final observation images missing")
    if result.get("policy_observations") != decisions+1:
        issue("terminal observation count mismatch")
    if result.get("stop_reason") == "task_success" and audit["task_result"] != "PASS":
        issue("online task success is not reproduced by independent evaluator")
    if result.get("overall_result") == "PASS" and result.get("stop_reason") != "task_success":
        issue("online overall PASS without successful terminal condition")
    audit.update(
        format="chopsticks.direct_policy_episode_audit.v1", terminal_marker_verified=True,
        episode_id=manifest["episode_id"], stop_reason=result.get("stop_reason"),
        episode_integrity="PASS" if not issues else "FAIL", integrity_issues=issues,
        integrity_issue_count=len(issues), verified_action_records=len(actions), verified_action_image_hashes=image_count,
        verified_final_image_hashes=final_image_count, acked_physics_steps=counted_action_steps,
        independent_task_result=("NOT_VERIFIED" if issues else "PASS" if audit["task_result"] == "PASS"
                                 and result.get("stop_reason") == "task_success" else "NOT_ACHIEVED"),
        asset_dependency_hashes_verified=False, model_identity_verified=False,
        policy_privileged_access_absence_verified=False)
    return audit
