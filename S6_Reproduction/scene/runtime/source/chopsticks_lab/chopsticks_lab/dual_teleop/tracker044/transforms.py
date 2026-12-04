"""Small, dependency-free rigid transforms using metres and XYZW quaternions.

``compose(a, b)`` represents ``T_a @ T_b``.  The relative tracker mapping
deliberately treats displacement and orientation separately: rotating a tracker
in place must not rotate its position around either coordinate-frame origin.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Tuple


Vector3 = Tuple[float, float, float]
Quaternion = Tuple[float, float, float, float]
QUATERNION_NORM_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Pose:
    """Position in metres and orientation as a quaternion in XYZW order."""

    position: Vector3
    orientation: Quaternion


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not a bool")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _vector(value: object, length: int, name: str) -> tuple:
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} numbers")
    return tuple(_number(item, f"{name}[{index}]")
                 for index, item in enumerate(value))


def _quaternion(value: object, name: str = "quaternion") -> Quaternion:
    quaternion = _vector(value, 4, name)
    norm = math.hypot(*quaternion)
    if abs(norm - 1.0) > QUATERNION_NORM_TOLERANCE:
        raise ValueError(
            f"{name} must have unit norm within "
            f"{QUATERNION_NORM_TOLERANCE}; got {norm}"
        )
    return tuple(component / norm for component in quaternion)


def validate_pose(pose: Pose) -> Pose:
    """Return an immutable, finite pose with a normalized near-unit quaternion.

    Quaternions whose norm differs from one by more than 0.001 are rejected.
    No values are coerced from strings or booleans.  Lists are accepted at the
    input boundary and copied into tuples.  All invalid inputs raise ValueError.
    """
    if not isinstance(pose, Pose):
        raise ValueError("pose must be a Pose instance")
    return Pose(_vector(pose.position, 3, "position"),
                _quaternion(pose.orientation, "orientation"))


def identity_pose() -> Pose:
    return Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def quaternion_multiply(a: Quaternion, b: Quaternion) -> Quaternion:
    """Return the Hamilton product, applying rotation b and then rotation a."""
    ax, ay, az, aw = _quaternion(a, "left quaternion")
    bx, by, bz, bw = _quaternion(b, "right quaternion")
    return _quaternion((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ))


def quaternion_inverse(q: Quaternion) -> Quaternion:
    """Return the inverse of a validated, normalized quaternion."""
    x, y, z, w = _quaternion(q)
    return (-x, -y, -z, w)


def rotate(q: Quaternion, v: Vector3) -> Vector3:
    """Rotate a finite three-vector by an XYZW quaternion."""
    x, y, z, w = _quaternion(q)
    vx, vy, vz = _vector(v, 3, "vector")
    # R(q) @ v, with entries formed before multiplication by v.  In particular,
    # this avoids doubling a large input vector even for the identity rotation.
    result = (
        (1.0 - 2.0 * (y * y + z * z)) * vx
        + 2.0 * (x * y - z * w) * vy
        + 2.0 * (x * z + y * w) * vz,
        2.0 * (x * y + z * w) * vx
        + (1.0 - 2.0 * (x * x + z * z)) * vy
        + 2.0 * (y * z - x * w) * vz,
        2.0 * (x * z - y * w) * vx
        + 2.0 * (y * z + x * w) * vy
        + (1.0 - 2.0 * (x * x + y * y)) * vz,
    )
    return _vector(result, 3, "rotated vector")


def compose(a: Pose, b: Pose) -> Pose:
    """Compose parent-to-child transforms as T_a @ T_b."""
    a, b = validate_pose(a), validate_pose(b)
    displacement = rotate(a.orientation, b.position)
    return validate_pose(Pose(
        tuple(left + right for left, right in zip(a.position, displacement)),
        quaternion_multiply(a.orientation, b.orientation),
    ))


def inverse(p: Pose) -> Pose:
    """Return the inverse rigid transform."""
    p = validate_pose(p)
    orientation = quaternion_inverse(p.orientation)
    return Pose(rotate(orientation, tuple(-item for item in p.position)),
                orientation)


def angle_between(a: Pose, b: Pose) -> float:
    """Return the shortest orientation difference in radians, in [0, pi]."""
    a, b = validate_pose(a), validate_pose(b)
    delta = quaternion_multiply(a.orientation,
                                quaternion_inverse(b.orientation))
    return 2.0 * math.atan2(math.hypot(*delta[:3]), abs(delta[3]))


def position_distance(a: Pose, b: Pose) -> float:
    """Return Euclidean position distance in metres."""
    a, b = validate_pose(a), validate_pose(b)
    return _number(math.dist(a.position, b.position), "position distance")


def bounded_pose_step(start: Pose, target: Pose, max_distance: float,
                      max_angle: float) -> Pose:
    """Bound translation and shortest-path rotation separately without overshoot."""
    start, target = validate_pose(start), validate_pose(target)
    max_distance = _number(max_distance, 'max_distance')
    max_angle = _number(max_angle, 'max_angle')
    if max_distance < 0 or max_angle < 0:
        raise ValueError('step budgets must be nonnegative')
    distance, angle = position_distance(start, target), angle_between(start, target)
    fraction = min(1., max_distance / distance) if distance else 1.
    position = tuple(a + fraction * (b-a) for a, b in zip(start.position, target.position))
    if angle <= max_angle or angle <= 1e-14:
        orientation = target.orientation
    else:
        # Quaternion exponential along the relative axis gives exact angular
        # progress; normalized linear interpolation would not be constant-speed.
        delta = quaternion_multiply(target.orientation, quaternion_inverse(start.orientation))
        if delta[3] < 0:
            delta = tuple(-v for v in delta)
        axis_norm = math.hypot(*delta[:3])
        factor = math.sin(max_angle / 2) / axis_norm
        increment = tuple(v * factor for v in delta[:3]) + (math.cos(max_angle/2),)
        orientation = quaternion_multiply(increment, start.orientation)
    return validate_pose(Pose(position, orientation))


def relative_target(
    human_start: Pose,
    human_current: Pose,
    robot_tcp_start: Pose,
    b_from_w_rotation: Quaternion,
    scale: float,
) -> Pose:
    """Map human displacement and world-frame rotation onto a robot TCP anchor.

    C = b_from_w_rotation rotates tracking-world vectors into robot-base axes.
    Position is p_robot0 + scale * C * (p_human - p_human0).
    Orientation is C * (R_human * inverse(R_human0)) * inverse(C) * R_robot0.

    ``scale`` must be finite and positive.  Tracker-to-hand and flange-to-TCP
    mounting transforms must be composed by the caller before/after mapping.
    """
    human_start = validate_pose(human_start)
    human_current = validate_pose(human_current)
    robot_tcp_start = validate_pose(robot_tcp_start)
    rotation = _quaternion(b_from_w_rotation, "base-from-world rotation")
    scale = _number(scale, "scale")
    if scale <= 0.0:
        raise ValueError("scale must be positive")

    displacement = rotate(rotation, tuple(
        current - start
        for start, current in zip(human_start.position, human_current.position)
    ))
    human_delta = quaternion_multiply(
        human_current.orientation, quaternion_inverse(human_start.orientation)
    )
    robot_delta = quaternion_multiply(
        quaternion_multiply(rotation, human_delta), quaternion_inverse(rotation)
    )
    return validate_pose(Pose(
        tuple(start + scale * delta
              for start, delta in zip(robot_tcp_start.position, displacement)),
        quaternion_multiply(robot_delta, robot_tcp_start.orientation),
    ))
