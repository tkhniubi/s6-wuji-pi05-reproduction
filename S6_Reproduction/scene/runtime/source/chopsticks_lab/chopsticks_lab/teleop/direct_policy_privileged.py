"""Pure privileged-observation geometry for an explicitly separate experiment.

All quaternion inputs/outputs use WXYZ. State arrays are world-frame
``[position3, quaternion4, linear_velocity3, angular_velocity3]``. Position and
linear velocity MUST refer to the same link origin, NOT a mixture of link pose
and COM velocity. IsaacLab ``root_link_state_w`` / ``body_link_state_w`` match
this contract; ``root_state_w`` may not. No Isaac, hardware or socket imports.

This module neither authorizes privileged observations nor moves a platform.
Old fixed-base acceptance and command protocols are deliberately unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
import math


DEFAULT_PALM_QUATERNION_IN_HAND_WXYZ = (math.sqrt(.5), -math.sqrt(.5), 0., 0.)
TILT_JOINT_NAMES = ("base_roll", "base_pitch")
TILT_ABSOLUTE_LIMIT_RAD = .15
TILT_DELTA_LIMIT_RAD = .04
TILT_SPEED_LIMIT_RAD_S = .2


class PrivilegedStateError(ValueError):
    """Invalid/ambiguous numerical state or exceeded tilt-drive boundary."""


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise PrivilegedStateError(f"{label} must be a finite number, not bool")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise PrivilegedStateError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise PrivilegedStateError(f"{label} must be finite")
    return result


def _vector(value, length, label):
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise PrivilegedStateError(f"{label} must contain {length} ordered values")
    return [_number(item, label) for item in value]


def _quaternion(value, label):
    q = _vector(value, 4, label)
    norm = math.hypot(*q)
    if norm == 0 or abs(norm-1.) > 1e-3:
        raise PrivilegedStateError(f"{label} must be a unit WXYZ quaternion within 0.001")
    return [item/norm for item in q]


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _add(a, b):
    return [x+y for x, y in zip(a, b)]


def _sub(a, b):
    return [x-y for x, y in zip(a, b)]


def _conjugate(q):
    return [q[0], -q[1], -q[2], -q[3]]


def _multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return [w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v]


def _rotate(q, v):
    uv = _cross(q[1:], v)
    uuv = _cross(q[1:], uv)
    return [value+2*(q[0]*a+b) for value, a, b in zip(v, uv, uuv)]


def relative_pen_state(pen_link_state_w, hand_link_state_w, *,
                       palm_offset_in_hand_m=(0., 0., 0.),
                       palm_quaternion_in_hand_wxyz=DEFAULT_PALM_QUATERNION_IN_HAND_WXYZ):
    """Return pen motion in a palm frame rigidly attached to the hand link.

    Default palm rotation is Rx(-90deg), matching the experiment's Wuji2 root
    initially at Rx(+90deg). The initial palm axes then match the old world
    axes. Pass an explicit identity rotation for a hand whose link frame already
    defines the desired palm axes. No assumed COM offset is silently corrected.

    Relative velocity includes the moving-frame term ``-omega x displacement``.
    Thus a pen rigidly co-moving with a rotating/translating hand has zero
    relative velocity and constant relative orientation, not fake pen spinning.
    """
    pen = _vector(pen_link_state_w, 13, "pen_link_state_w")
    hand = _vector(hand_link_state_w, 13, "hand_link_state_w")
    pen_q = _quaternion(pen[3:7], "pen quaternion")
    hand_q = _quaternion(hand[3:7], "hand quaternion")
    offset = _vector(palm_offset_in_hand_m, 3, "palm offset")
    palm_q_h = _quaternion(palm_quaternion_in_hand_wxyz, "palm quaternion in hand")
    palm_q_w = _quaternion(_multiply(hand_q, palm_q_h), "world palm quaternion")
    offset_w = _rotate(hand_q, offset)
    palm_p_w = _add(hand[:3], offset_w)
    palm_v_w = _add(hand[7:10], _cross(hand[10:13], offset_w))
    displacement_w = _sub(pen[:3], palm_p_w)
    inverse_palm = _conjugate(palm_q_w)
    relative_q = _quaternion(_multiply(inverse_palm, pen_q), "relative pen quaternion")
    if relative_q[0] < 0:  # Deterministic sign where possible; q and -q are equivalent.
        relative_q = [-item for item in relative_q]
    relative_linear = _rotate(inverse_palm, _sub(
        _sub(pen[7:10], palm_v_w), _cross(hand[10:13], displacement_w)))
    relative_angular = _rotate(inverse_palm, _sub(pen[10:13], hand[10:13]))
    result = dict(
        frame="PALM_RIGIDLY_ATTACHED_TO_HAND_LINK", quaternion_order="wxyz",
        position_m=_rotate(inverse_palm, displacement_w), quaternion_wxyz=relative_q,
        long_axis=_rotate(relative_q, [1., 0., 0.]),
        linear_velocity_m_s=relative_linear, angular_velocity_rad_s=relative_angular,
        linear_speed_m_s=math.hypot(*relative_linear), angular_speed_rad_s=math.hypot(*relative_angular),
        palm_link_state_w=[*palm_p_w, *palm_q_w, *palm_v_w, *hand[10:13]],
        hand_link_linear_speed_m_s=math.hypot(*hand[7:10]),
        hand_link_angular_speed_rad_s=math.hypot(*hand[10:13]),
        velocity_origin="LINK_ORIGIN_NOT_COM", privileged_simulator_state=True)
    for label, value in result.items():
        if isinstance(value, list):
            for element in value:
                _number(element, label)
        elif isinstance(value, float):
            _number(value, label)
    return result


def moving_palm_support(pen_link_state_w, hand_link_state_w, *,
                        hand_contact_force_norm_sum_n, floor_contact_n,
                        palm_offset_in_hand_m=(0., 0., 0.),
                        palm_quaternion_in_hand_wxyz=DEFAULT_PALM_QUATERNION_IN_HAND_WXYZ,
                        platform_linear_speed_limit_m_s=.002,
                        platform_angular_speed_limit_rad_s=.02):
    """Recompute relative support and settlement, without trusting online flags.

    The old support volume is translated into the initial palm frame: x in
    (-.18,.18), y in (-.04,.30), z>-.06 metres (old root z=.45, pen z>.39).
    Existing contact and pen speed thresholds are unchanged but speeds are now
    RELATIVE to the moving palm. This is a different experimental acceptance
    mode, not a retroactive change to fixed-base evidence.

    ``platform_stationary`` and ``settled_with_stationary_platform`` are extra
    explicit criteria; they do not silently replace ``settled``. No duration or
    30-degree reorientation is certified by a single sample.
    """
    relative = relative_pen_state(pen_link_state_w, hand_link_state_w,
                                  palm_offset_in_hand_m=palm_offset_in_hand_m,
                                  palm_quaternion_in_hand_wxyz=palm_quaternion_in_hand_wxyz)
    hand_force = _number(hand_contact_force_norm_sum_n, "hand contact force norm sum")
    floor_force = _number(floor_contact_n, "floor contact force norm")
    if min(hand_force, floor_force) < 0:
        raise PrivilegedStateError("contact force norms must be nonnegative")
    linear_limit = _number(platform_linear_speed_limit_m_s, "platform linear speed limit")
    angular_limit = _number(platform_angular_speed_limit_rad_s, "platform angular speed limit")
    if min(linear_limit, angular_limit) <= 0:
        raise PrivilegedStateError("platform stationary limits must be positive")
    x, y, z = relative["position_m"]
    support_reasons = [reason for reason, failure in (
        ("palm_x_extent", not -.18 < x < .18), ("palm_y_extent", not -.04 < y < .30),
        ("palm_z_clearance", not z > -.06), ("hand_contact", not hand_force > .015),
        ("floor_contact", not floor_force < .001),
    ) if failure]
    settled_reasons = support_reasons + [reason for reason, failure in (
        ("relative_linear_speed", not relative["linear_speed_m_s"] < .03),
        ("relative_angular_speed", not relative["angular_speed_rad_s"] < .5),
    ) if failure]
    stationary_reasons = [reason for reason, failure in (
        ("platform_linear_speed", not relative["hand_link_linear_speed_m_s"] < linear_limit),
        ("platform_angular_speed", not relative["hand_link_angular_speed_rad_s"] < angular_limit),
    ) if failure]
    axis = relative["long_axis"]
    projection = math.hypot(axis[0], axis[1])
    return dict(
        relative=relative, supported=not support_reasons, settled=not settled_reasons,
        support_reasons=support_reasons, settled_reasons=settled_reasons,
        platform_stationary=not stationary_reasons, platform_stationary_reasons=stationary_reasons,
        settled_with_stationary_platform=not settled_reasons and not stationary_reasons,
        platform_stationary_thresholds=dict(linear_speed_m_s=linear_limit, angular_speed_rad_s=angular_limit),
        long_axis_xy_projection=projection,
        planar_axis_angle_rad=math.atan2(axis[1], axis[0]) if projection > .5 else None,
        out_of_plane_tilt_rad=math.asin(max(-1., min(1., axis[2]))),
        acceptance_mode="MOVING_PALM_RELATIVE_STATE_SINGLE_SAMPLE",
        task_success="NOT_EVALUATED_FROM_ONE_SAMPLE")


def validate_tilt_targets(requested_targets_rad, *, current_targets_rad, steps, dt):
    """Return a complete tilt-target dict, without changing the old contract.

    Sparse targets are allowed; missing axes retain the authoritative float64
    target cache. This helper must only be invoked in an explicitly enabled
    driven-joint platform mode. It does not authorize root-pose teleportation.
    """
    if not isinstance(current_targets_rad, Mapping) or set(current_targets_rad) != set(TILT_JOINT_NAMES):
        raise PrivilegedStateError("current tilt targets must contain exactly base_roll and base_pitch")
    if not isinstance(requested_targets_rad, Mapping) or not set(requested_targets_rad).issubset(TILT_JOINT_NAMES):
        raise PrivilegedStateError("requested tilt targets may only name base_roll and base_pitch")
    if type(steps) is not int or not 1 <= steps <= 60:
        raise PrivilegedStateError("steps must be an integer in [1,60]")
    dt = _number(dt, "dt")
    if dt <= 0 or not math.isfinite(steps*dt):
        raise PrivilegedStateError("dt must be positive and action duration finite")
    targets = {}
    for name in TILT_JOINT_NAMES:
        current = _number(current_targets_rad[name], name)
        target = _number(requested_targets_rad.get(name, current), name)
        if not -TILT_ABSOLUTE_LIMIT_RAD <= current <= TILT_ABSOLUTE_LIMIT_RAD:
            raise PrivilegedStateError(f"current {name} outside platform travel limits")
        if not -TILT_ABSOLUTE_LIMIT_RAD <= target <= TILT_ABSOLUTE_LIMIT_RAD:
            raise PrivilegedStateError(f"target {name} outside platform travel limits")
        delta = abs(target-current)
        if delta > TILT_DELTA_LIMIT_RAD and not math.isclose(delta, TILT_DELTA_LIMIT_RAD, rel_tol=0, abs_tol=1e-12):
            raise PrivilegedStateError(f"target {name} exceeds .04rad per-action delta")
        speed_delta_limit = TILT_SPEED_LIMIT_RAD_S*steps*dt
        if delta > speed_delta_limit and not math.isclose(delta, speed_delta_limit, rel_tol=0, abs_tol=1e-12):
            raise PrivilegedStateError(f"target {name} exceeds .2rad/s slew bound")
        targets[name] = target
    return targets
