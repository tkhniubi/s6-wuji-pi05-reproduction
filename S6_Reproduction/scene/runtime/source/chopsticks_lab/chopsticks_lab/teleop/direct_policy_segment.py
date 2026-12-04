"""Pure-math diagnostics for a bounded, already executed simulator segment.

States are world-frame [position3, quaternion_wxyz4, link_linear_velocity3,
angular_velocity3]. Positions and velocities must describe the same link
origin. No success, support, or stationarity threshold is evaluated here.
"""

from __future__ import annotations

from collections.abc import Mapping
import math


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    result = [_finite(item) for item in value]
    return None if any(item is None for item in result) else result


def _normalize(q):
    scale = max(abs(item) for item in q)
    if not scale:
        return None
    scaled = [item / scale for item in q]
    norm = math.hypot(*scaled)
    normalized = [item / norm for item in scaled]
    # The tie at w=0 also has a deterministic sign, including exact pi turns.
    if next(item for item in normalized if item != 0.) < 0:
        normalized = [-item for item in normalized]
    return normalized


def _state(value):
    result = _vector(value, 13)
    if result is None:
        return None
    quaternion = _normalize(result[3:7])
    if quaternion is None:
        return None
    result[3:7] = quaternion
    return result


def _rotation_vector(start, end):
    # q_end * conjugate(q_start) expresses the rotation in WORLD coordinates.
    w, x, y, z = end
    v, i, j, k = start[0], -start[1], -start[2], -start[3]
    delta = _normalize([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                        w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])
    magnitude = math.hypot(*delta[1:])
    if magnitude == 0.:
        return [0., 0., 0.]
    angle = 2. * math.atan2(magnitude, delta[0])
    return [item / magnitude * angle for item in delta[1:]]


def _stats(values):
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    middle = None
    if ordered:
        middle = ordered[midpoint]
        if len(ordered) % 2 == 0:
            low = ordered[midpoint-1]
            middle = low + (middle-low)/2.  # Norms are nonnegative; avoid overflow.
    return dict(count=len(values), median=middle, max=ordered[-1] if ordered else None)


def _motion_summary(samples, dt, state_key):
    states = [(step, _state(row.get(state_key))) if step is not None else (None, None)
              for step, row in samples]
    valid_states = [(step, state) for step, state in states if state is not None]
    measurements = {name: dict(api=[], derived=[], discrepancy=[], last=None)
                    for name in ("linear", "angular")}
    rejected = dict(invalid_endpoint=0, nonconsecutive_step=0, nonfinite_difference=0)
    valid_intervals = 0
    for (start_step, start), (end_step, end) in zip(states, states[1:]):
        if start is None or end is None:
            rejected["invalid_endpoint"] += 1
            continue
        if end_step - start_step != 1:
            rejected["nonconsecutive_step"] += 1
            continue
        derived = dict(linear=[(b-a)/dt for a, b in zip(start[:3], end[:3])],
                       angular=[item/dt for item in _rotation_vector(start[3:7], end[3:7])])
        api = dict(linear=end[7:10], angular=end[10:13])
        differences = {name: [a-b for a, b in zip(derived[name], api[name])]
                       for name in measurements}
        norms = {name: [math.hypot(*api[name]), math.hypot(*derived[name]),
                        math.hypot(*differences[name])] for name in measurements}
        if not all(math.isfinite(value) for values in norms.values() for value in values):
            rejected["nonfinite_difference"] += 1
            continue
        valid_intervals += 1
        for name, values in measurements.items():
            for key, norm in zip(("api", "derived", "discrepancy"), norms[name]):
                values[key].append(norm)
            values["last"] = dict(start_physics_step=start_step, end_physics_step=end_step,
                                  api_end_tick=api[name], pose_interval_average=derived[name],
                                  pose_minus_api=differences[name])
    result = dict(valid_state_samples=len(valid_states),
                  invalid_state_samples=len(states)-len(valid_states),
                  valid_intervals=valid_intervals, rejected_intervals=rejected)
    for name, values in measurements.items():
        result[f"{name}_world_{'m_s' if name == 'linear' else 'rad_s'}"] = dict(
            api_end_tick_norm=_stats(values["api"]),
            pose_interval_average_norm=_stats(values["derived"]),
            vector_discrepancy_norm=_stats(values["discrepancy"]),
            last_valid_interval=values["last"])
    result["first_to_last_pose_change"] = None
    if valid_states:
        start_step, start = valid_states[0]
        end_step, end = valid_states[-1]
        displacement = [b-a for a, b in zip(start[:3], end[:3])]
        rotation = _rotation_vector(start[3:7], end[3:7])
        if all(math.isfinite(value) for value in displacement + rotation + [math.hypot(*displacement)]):
            result["first_to_last_pose_change"] = dict(
                start_physics_step=start_step, end_physics_step=end_step,
                displacement_w_m=displacement, displacement_norm_m=math.hypot(*displacement),
                shortest_rotation_vector_w_rad=rotation, shortest_rotation_angle_rad=math.hypot(*rotation))
        result["last_valid_api_velocity_w"] = dict(
            physics_step=end_step, linear_m_s=end[7:10], angular_rad_s=end[10:13])
    else:
        result["last_valid_api_velocity_w"] = None
    return result


def _contact_summary(samples):
    contacts = []
    invalid = 0
    missing = 0
    for step, row in samples:
        raw = row.get("contact_force_vectors_on_pen_w_n")
        if raw is None:
            missing += 1
            continue
        if step is None or not isinstance(raw, Mapping):
            invalid += 1
            continue
        vectors = {key: _vector(value, 3) for key, value in raw.items()}
        if any(not isinstance(key, str) or value is None for key, value in vectors.items()):
            invalid += 1
            continue
        norms = {key: math.hypot(*value) for key, value in vectors.items()}
        total = sum(norms.values())
        net = math.hypot(*(sum(vector[axis] for vector in vectors.values()) for axis in range(3)))
        if not math.isfinite(total) or not math.isfinite(net):
            invalid += 1
            continue
        contacts.append((step, norms, total, net))

    def range_summary(values):
        return dict(observed_samples=len(values), min=min(values) if values else None,
                    peak=max(values) if values else None,
                    first=values[0] if values else None, last=values[-1] if values else None,
                    change=values[-1]-values[0] if values else None)

    bodies = {}
    for path in sorted({path for _, norms, _, _ in contacts for path in norms}):
        observed = [(step, norms[path]) for step, norms, _, _ in contacts if path in norms]
        bodies[path] = range_summary([norm for _, norm in observed]) | dict(
            first_observed_physics_step=observed[0][0], last_observed_physics_step=observed[-1][0],
            nonzero_samples=sum(norm > 0. for _, norm in observed))
    return dict(
        valid_samples=len(contacts), missing_samples=missing, invalid_samples=invalid,
        first_observed_physics_step=contacts[0][0] if contacts else None,
        last_observed_physics_step=contacts[-1][0] if contacts else None,
        force_norm_sum_n=range_summary([total for _, _, total, _ in contacts]),
        net_force_norm_n=range_summary([net for _, _, _, net in contacts]),
        by_body_force_norm_n=bodies,
        first_nonzero_bodies=sorted(path for path, norm in contacts[0][1].items() if norm > 0.) if contacts else [],
        last_nonzero_bodies=sorted(path for path, norm in contacts[-1][1].items() if norm > 0.) if contacts else [],
        caveat="Observed contact loads only; missing bodies are not zero-filled. Nonzero contact does not certify support.")


def summarize_segment(rows, dt):
    """Summarize baseline + per-tick observations of one executed action.

    Each row may contain ``physics_step`` (nonnegative integer),
    ``pen_link_state_w13``, ``mount_link_state_w13``, and optional
    ``contact_force_vectors_on_pen_w_n`` mapping body paths to world vec3.
    ``dt`` is the positive physics timestep in seconds. Include the baseline
    BEFORE the action plus every tick to cover every executed interval.

    Invalid rows/values and nonconsecutive timestamps are excluded, with counts;
    they are never interpolated or bridged. Duplicate/backward steps are invalid.
    API and pose statistics use the same accepted interval endpoints. A single
    row retains its API reading but has no inferred velocity statistics.
    The return value contains only JSON-compatible objects and finite numbers.
    """
    dt = _finite(dt)
    if dt is None or dt <= 0.:
        raise ValueError("dt must be a finite positive physics timestep")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be an ordered list or tuple")
    samples = []
    highest_step = -1
    for row in rows:
        row = row if isinstance(row, Mapping) else {}
        step = row.get("physics_step")
        if type(step) is not int or step < 0 or step <= highest_step:
            step = None
        else:
            highest_step = step
        samples.append((step, row))
    valid_steps = [step for step, _ in samples if step is not None]
    return dict(
        schema="direct_policy_segment_v1", frame="WORLD", quaternion_order="wxyz",
        velocity_origin="LINK_ORIGIN_NOT_COM", diagnostic_only=True,
        sample_window=dict(input_samples=len(rows), valid_step_samples=len(valid_steps),
                           invalid_step_samples=len(rows)-len(valid_steps), physics_dt_s=dt,
                           first_physics_step=valid_steps[0] if valid_steps else None,
                           last_physics_step=valid_steps[-1] if valid_steps else None),
        pen=_motion_summary(samples, dt, "pen_link_state_w13"),
        mount=_motion_summary(samples, dt, "mount_link_state_w13"),
        contacts=_contact_summary(samples),
        caveat=("API velocities are instantaneous end-tick readings; pose differences are interval averages. "
                "Their discrepancy is diagnostic, not proof of a simulator error or task success. "
                "Quaternion differences use the shortest rotation and cannot resolve turns exceeding pi per tick. "
                "Endpoint pose changes can span excluded intervals and do not describe the intervening path."))
