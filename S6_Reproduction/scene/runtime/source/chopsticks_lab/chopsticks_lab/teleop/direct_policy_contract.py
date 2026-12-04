"""Pure, bounded command contract for an asynchronous simulation experiment.

This is NOT a robot hardware interface or a realtime safety controller.  The
caller owns single-use observations, command-ID replay detection, physics-step
accounting and atomic mailbox consumption.  This stateless validator checks one
command against the *current* observation and target cache; it never clips,
mutates inputs, advances physics or executes a trajectory.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from numbers import Real


MAX_COMMAND_BYTES = 16 * 1024
MAX_STEPS = 60
MAX_DELTA_RAD = 0.20
MAX_TARGET_SPEED_RAD_S = 2.0
COMMAND_FIELDS = frozenset({
    "episode_id", "observation_id", "command_id", "targets_rad", "steps", "reason",
})


class DirectPolicyCommandError(ValueError):
    """Malformed command, stale observation or exceeded command boundary."""


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DirectPolicyCommandError(f"{name} must be a finite real number, not bool")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise DirectPolicyCommandError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise DirectPolicyCommandError(f"{name} must be finite")
    return result


def _text(value, name, max_length):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise DirectPolicyCommandError(f"{name} must be a nonempty string of at most {max_length} characters")
    if any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise DirectPolicyCommandError(f"{name} contains invalid/control characters")
    return value


def _observation_id(value):
    if type(value) is int and 0 <= value <= 2**53 - 1:
        return value
    if isinstance(value, str):
        return _text(value, "observation_id", 128)
    raise DirectPolicyCommandError("observation_id must be a nonnegative integer or nonempty string")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DirectPolicyCommandError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise DirectPolicyCommandError(f"nonfinite JSON constant: {value}")


def validate_command(raw_bytes, *, episode_id, observation_id, joint_names,
                     current_targets, limits, dt, remaining_steps):
    """Return full ordered targets, steps, reason and command_id, or raise.

    ``targets_rad`` is a sparse name -> absolute joint-target mapping; omitted
    joints retain their current targets and an empty mapping is a hold.  Limits
    are a name -> (lower, upper) mapping, in radians.  The per-command target
    displacement and its average over ``steps * dt`` are bounded; the caller
    must interpolate drives over those steps to enforce the intended slew rate.
    The speed bound does not certify measured physical joint velocity.
    """
    if not isinstance(raw_bytes, bytes) or not 0 < len(raw_bytes) <= MAX_COMMAND_BYTES:
        raise DirectPolicyCommandError("command must be nonempty bytes of at most 16 KiB")
    try:
        command = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
    except DirectPolicyCommandError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DirectPolicyCommandError(f"invalid JSON command: {type(exc).__name__}") from exc
    if not isinstance(command, dict) or set(command) != COMMAND_FIELDS:
        raise DirectPolicyCommandError("command must contain exactly the six command schema fields")

    expected_episode = _text(episode_id, "expected episode_id", 128)
    if _text(command["episode_id"], "episode_id", 128) != expected_episode:
        raise DirectPolicyCommandError("episode_id does not match current episode")
    expected_observation = _observation_id(observation_id)
    supplied_observation = _observation_id(command["observation_id"])
    if (type(supplied_observation) is not type(expected_observation)
            or supplied_observation != expected_observation):
        raise DirectPolicyCommandError("observation_id does not match current observation")
    command_id = _text(command["command_id"], "command_id", 128)
    reason = _text(command["reason"], "reason", 2048)

    steps = command["steps"]
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise DirectPolicyCommandError(f"steps must be an integer in [1, {MAX_STEPS}]")
    if type(remaining_steps) is not int or remaining_steps < 0:
        raise DirectPolicyCommandError("remaining_steps must be a nonnegative integer")
    if steps > remaining_steps:
        raise DirectPolicyCommandError("steps exceeds remaining physics-step budget")
    step_dt = _number(dt, "dt")
    duration = steps * step_dt
    if step_dt <= 0 or not math.isfinite(duration):
        raise DirectPolicyCommandError("dt must be positive and command duration finite")

    if not isinstance(joint_names, (list, tuple)) or not joint_names:
        raise DirectPolicyCommandError("joint_names must be a nonempty ordered list or tuple")
    names = [_text(name, "joint name", 128) for name in joint_names]
    if len(set(names)) != len(names):
        raise DirectPolicyCommandError("joint_names must be unique")
    if not isinstance(current_targets, (list, tuple)) or len(current_targets) != len(names):
        raise DirectPolicyCommandError("current_targets must be ordered with one value per joint")
    if not isinstance(limits, Mapping) or set(limits) != set(names):
        raise DirectPolicyCommandError("limits must contain exactly the named joints")
    old_targets = [_number(value, "current target") for value in current_targets]
    bounds = []
    for name, current in zip(names, old_targets):
        pair = limits[name]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise DirectPolicyCommandError(f"limits for {name} must be a lower/upper pair")
        lower, upper = (_number(value, f"limit for {name}") for value in pair)
        if lower > upper or not lower <= current <= upper:
            raise DirectPolicyCommandError(f"invalid limits or current target outside limits for {name}")
        bounds.append((lower, upper))

    requested = command["targets_rad"]
    if not isinstance(requested, dict) or not set(requested).issubset(names):
        raise DirectPolicyCommandError("targets_rad must be a sparse mapping of known joint names")
    targets = list(old_targets)
    for index, name in enumerate(names):
        if name not in requested:
            continue
        target = _number(requested[name], f"target for {name}")
        lower, upper = bounds[index]
        if not lower <= target <= upper:
            raise DirectPolicyCommandError(f"target outside joint limits for {name}")
        delta = abs(target - old_targets[index])
        # Only floating-point arithmetic roundoff is tolerated (1e-12 rad).
        if delta > MAX_DELTA_RAD and not math.isclose(delta, MAX_DELTA_RAD, rel_tol=0, abs_tol=1e-12):
            raise DirectPolicyCommandError(f"target delta exceeds {MAX_DELTA_RAD} rad for {name}")
        speed_bound = MAX_TARGET_SPEED_RAD_S * duration
        if delta > speed_bound and not math.isclose(delta, speed_bound, rel_tol=0, abs_tol=1e-12):
            raise DirectPolicyCommandError(f"target speed exceeds {MAX_TARGET_SPEED_RAD_S} rad/s for {name}")
        targets[index] = target
    return {"targets": targets, "steps": steps, "reason": reason, "command_id": command_id}
