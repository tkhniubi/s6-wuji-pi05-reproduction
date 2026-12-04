"""Pure mixed-unit command contract for a mobile-hand tabletop grasp.

This protocol deliberately uses ``targets`` rather than ``targets_rad``:
base_x/y/z are metres; all finger and base rotation joints are radians. Units
are mandatory observation metadata, never inferred from a supplied command.
No simulation, hardware, I/O, clipping, trajectory planning or execution occurs.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math

from .direct_policy_contract import (
    DirectPolicyCommandError, _number, _observation_id, _reject_constant,
    _text, _unique_object,
)


MAX_COMMAND_BYTES = 16 * 1024
MAX_STEPS = 120
COMMAND_FIELDS = frozenset({'episode_id', 'observation_id', 'command_id', 'targets', 'steps', 'reason'})
TRANSLATION_JOINT_NAMES = ('base_x', 'base_y', 'base_z')
ROTATION_JOINT_NAMES = ('base_roll', 'base_pitch', 'base_yaw')
STAGE_JOINT_NAMES = TRANSLATION_JOINT_NAMES + ROTATION_JOINT_NAMES
STAGE_LIMITS = {name: (-.25, .25) for name in TRANSLATION_JOINT_NAMES} | {
    name: (-1.2, 1.2) for name in ROTATION_JOINT_NAMES}
FINGER_MAX_DELTA_RAD = .25
FINGER_MAX_SPEED_RAD_S = 2.
TRANSLATION_MAX_DELTA_M = .02
TRANSLATION_MAX_SPEED_M_S = .1
ROTATION_MAX_DELTA_RAD = .10
ROTATION_MAX_SPEED_RAD_S = .5


class DirectGraspCommandError(DirectPolicyCommandError):
    """Invalid mixed-unit command or exceeded motion/episode boundary."""


def _within(value, bound):
    return value <= bound or math.isclose(value, bound, rel_tol=0., abs_tol=1e-12)


def validate_command(raw_bytes, *, episode_id, observation_id, joint_names,
                     current_targets, limits, joint_units, dt, remaining_steps):
    """Validate one sparse absolute command and return ordered mixed-unit targets.

    ``joint_names`` must contain 20 distinct native ``r_*`` names plus the six
    declared stage joints, in runtime articulation order. The caller must use
    the returned complete target list to interpolate physical drive targets.
    Measured joint velocity is a separate observation, not a command guarantee.
    """
    try:
        return _validate(raw_bytes, episode_id=episode_id, observation_id=observation_id,
            joint_names=joint_names, current_targets=current_targets, limits=limits,
            joint_units=joint_units, dt=dt, remaining_steps=remaining_steps)
    except DirectGraspCommandError:
        raise
    except DirectPolicyCommandError as exc:
        raise DirectGraspCommandError(str(exc)) from exc


def _validate(raw_bytes, *, episode_id, observation_id, joint_names,
              current_targets, limits, joint_units, dt, remaining_steps):
    if not isinstance(raw_bytes, bytes) or not 0 < len(raw_bytes) <= MAX_COMMAND_BYTES:
        raise DirectGraspCommandError('command must be nonempty bytes of at most 16 KiB')
    try:
        command = json.loads(raw_bytes.decode('utf-8'), object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
    except DirectPolicyCommandError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DirectGraspCommandError(f'invalid JSON command: {type(exc).__name__}') from exc
    if not isinstance(command, dict) or set(command) != COMMAND_FIELDS:
        raise DirectGraspCommandError('command must contain exactly six fields including mixed-unit targets')
    if _text(command['episode_id'], 'episode_id', 128) != _text(episode_id, 'expected episode_id', 128):
        raise DirectGraspCommandError('episode_id does not match current episode')
    expected_observation = _observation_id(observation_id)
    actual_observation = _observation_id(command['observation_id'])
    if type(actual_observation) is not type(expected_observation) or actual_observation != expected_observation:
        raise DirectGraspCommandError('observation_id does not match current observation')
    command_id = _text(command['command_id'], 'command_id', 128)
    reason = _text(command['reason'], 'reason', 2048)
    steps = command['steps']
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise DirectGraspCommandError('steps must be an integer in [1,120]')
    if type(remaining_steps) is not int or remaining_steps < 0 or steps > remaining_steps:
        raise DirectGraspCommandError('command exceeds remaining physics-step budget')
    step_dt = _number(dt, 'dt')
    if not math.isclose(step_dt, 1 / 240, rel_tol=0., abs_tol=1e-15):
        raise DirectGraspCommandError('mobile grasp contract requires 240 Hz physics dt')
    duration = steps * step_dt
    if not isinstance(joint_names, (tuple, list)) or len(joint_names) != 26:
        raise DirectGraspCommandError('joint_names must contain the 26 ordered articulation joints')
    names = [_text(name, 'joint name', 128) for name in joint_names]
    if (len(set(names)) != 26 or not set(STAGE_JOINT_NAMES).issubset(names)
            or len([name for name in names if name.startswith('r_')]) != 20):
        raise DirectGraspCommandError('expected 20 unique r_* joints plus base_x/y/z/roll/pitch/yaw')
    expected_units = {name: 'm' if name in TRANSLATION_JOINT_NAMES else 'rad' for name in names}
    if not isinstance(joint_units, Mapping) or dict(joint_units) != expected_units:
        raise DirectGraspCommandError('joint_units must explicitly distinguish translation metres and rotation radians')
    if not isinstance(current_targets, (tuple, list)) or len(current_targets) != len(names):
        raise DirectGraspCommandError('current_targets must follow all 26 ordered joints')
    if not isinstance(limits, Mapping) or set(limits) != set(names):
        raise DirectGraspCommandError('limits must contain exactly the named joints')
    previous = [_number(value, 'current target') for value in current_targets]
    bounds = []
    for name, current in zip(names, previous):
        pair = limits[name]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise DirectGraspCommandError(f'{name}: expected lower/upper limit pair')
        low, high = (_number(value, f'{name} joint limit') for value in pair)
        if low > high or not low <= current <= high:
            raise DirectGraspCommandError(f'{name}: invalid limits or current target outside limits')
        if name in STAGE_LIMITS:
            outer_low, outer_high = STAGE_LIMITS[name]
            if low < outer_low or high > outer_high:
                raise DirectGraspCommandError(f'{name}: limits exceed declared stage travel')
        bounds.append((low, high))
    requested = command['targets']
    if not isinstance(requested, dict) or not set(requested).issubset(names):
        raise DirectGraspCommandError('targets must be a sparse mapping of known articulation joints')
    targets = list(previous)
    for index, name in enumerate(names):
        if name not in requested:
            continue
        target = _number(requested[name], f'{name} target')
        low, high = bounds[index]
        if not low <= target <= high:
            raise DirectGraspCommandError(f'{name}: target outside joint limits')
        if name in TRANSLATION_JOINT_NAMES:
            change_bound, speed_bound = TRANSLATION_MAX_DELTA_M, TRANSLATION_MAX_SPEED_M_S
        elif name in ROTATION_JOINT_NAMES:
            change_bound, speed_bound = ROTATION_MAX_DELTA_RAD, ROTATION_MAX_SPEED_RAD_S
        else:
            change_bound, speed_bound = FINGER_MAX_DELTA_RAD, FINGER_MAX_SPEED_RAD_S
        delta = abs(target - previous[index])
        if not _within(delta, change_bound):
            raise DirectGraspCommandError(f'{name}: per-command target change exceeds {change_bound} {expected_units[name]}')
        if not _within(delta, speed_bound * duration):
            raise DirectGraspCommandError(f'{name}: target slew exceeds {speed_bound} {expected_units[name]}/s')
        targets[index] = target
    return dict(targets=targets, joint_units=expected_units, steps=steps,
                reason=reason, command_id=command_id)


validate_grasp_command = validate_command
