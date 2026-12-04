"""Simulation-only SAT1/2 coordinator with explicit, independent arm admission.

No ROS, hardware calls or glove ownership.  Wire observations are grouped by
system role, never by device slot.  Pose timestamps belong to the headset clock;
host time is only compared with other host observations.  This class creates
task-space goals and a soft upper-arm direction/orientation reference, not joint
commands. Orientation mode also observes axial twist and is explicitly selected.
"""
from dataclasses import dataclass, field, replace
import math

from .sat1_protocol import decode_packet
from .pose_filter import AdaptivePoseFilter
from .tracker044.engine import Config
from .tracker044.transforms import (
    Pose, compose, inverse, relative_target, rotate, quaternion_multiply,
    quaternion_inverse, position_distance, angle_between, bounded_pose_step,
    validate_pose,
)

SIDES = ('left', 'right')
SIDE_ROLES = {'left': ('LW', 'LU'), 'right': ('RW', 'RU')}
DIRECTION_REFERENCE = 'relative_world_rotation_at_takeover_applied_to_robot_shoulder_elbow_direction'
ORIENTATION_REFERENCE = 'relative_world_rotation_at_takeover_applied_to_robot_upper_link_orientation'


def _arm_config(side):
    return Config(arm=side, translation_scale=.8, max_linear_speed=.9,
                  max_angular_speed=3., relative_workspace_enabled=False,
                  input_rate_policy='warn')


def _unit(values):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError('upper_arm_direction_requires_three_values')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('nonfinite_upper_arm_direction')
    norm = math.hypot(*values)
    if norm < 1e-8:
        raise ValueError('degenerate_upper_arm_direction')
    return tuple(float(v) / norm for v in values)


def _pose(sample):
    # The decoder checks the wire's 0.99..1.01 squared-norm tolerance.  The math
    # library intentionally uses a tighter tolerance, so normalize at this seam.
    q = tuple(sample.orientation_xyzw)
    norm = math.hypot(*q)
    return validate_pose(Pose(tuple(sample.position_m), tuple(v / norm for v in q)))


@dataclass(frozen=True)
class Sat1Config:
    left: Config = field(default_factory=lambda: _arm_config('left'))
    right: Config = field(default_factory=lambda: _arm_config('right'))
    control_side: str = 'right'
    pair_skew_s: float = .05
    input_filter_tau_s: float = .04
    max_retired_contexts: int = 256
    upper_reference: str = DIRECTION_REFERENCE
    adaptive_filter: dict | None = None

    def __post_init__(self):
        if self.control_side not in (*SIDES, 'bilateral'):
            raise ValueError('invalid_control_side')
        if not math.isfinite(self.pair_skew_s) or not 0 < self.pair_skew_s <= .25:
            raise ValueError('invalid_pair_skew')
        if not math.isfinite(self.input_filter_tau_s) or self.input_filter_tau_s < 0:
            raise ValueError('invalid_input_filter_tau')
        if self.left.arm != 'left' or self.right.arm != 'right':
            raise ValueError('side_config_mismatch')
        if type(self.max_retired_contexts) is not int or self.max_retired_contexts < 1:
            raise ValueError('invalid_retired_context_limit')
        if self.upper_reference not in (DIRECTION_REFERENCE, ORIENTATION_REFERENCE):
            raise ValueError('invalid_upper_reference')
        if self.adaptive_filter is not None:
            AdaptivePoseFilter(**self.adaptive_filter)


@dataclass
class RoleState:
    sample: object = None
    identity: tuple | None = None
    deadline: float = -math.inf
    last_new_received: float = -math.inf
    valid_after_seq: int = -1
    reset_source_cutoff: float | None = None
    needs_post_reset_baseline: bool = False


@dataclass
class Sat1ArmState:
    active: bool = False
    sample: object = None
    upper_sample: object = None
    human: Pose | None = None
    human_anchor: Pose | None = None
    robot_anchor: Pose | None = None
    upper_anchor: tuple | None = None
    direction_anchor: tuple | None = None
    upper_arm_direction: tuple | None = None
    orientation_anchor: tuple | None = None
    upper_arm_orientation: tuple | None = None
    hold: Pose | None = None
    desired: Pose | None = None
    last_goal: Pose | None = None
    last_goal_at: float = -math.inf
    input_goal_at: float = -math.inf
    first_output: bool = False
    reason: str = 'OFF'
    input_warnings: int = 0
    last_input_warning: dict | None = None
    filtered_human: Pose | None = None
    filtered_upper: Pose | None = None
    wrist_filter_seq: int = -1
    upper_filter_seq: int = -1
    wrist_filter_at: float = -math.inf
    upper_filter_at: float = -math.inf
    adaptive_filters: dict = field(default_factory=dict)


@dataclass
class Sat1Decision:
    phase: str
    reason: str
    goals: dict | None = None
    upper_arm_directions: dict = field(default_factory=dict)
    limited: dict = field(default_factory=dict)
    request_stop: bool = False
    request_start: bool = False
    upper_arm_orientations: dict = field(default_factory=dict)


class Sat1Coordinator:
    """One arm needs one fresh wrist and one fresh upper-arm reference.

    ``feedback`` supplies actual Link7 poses and actual base-frame shoulder-to-
    elbow directions; orientation mode additionally needs the actual upper-link
    orientation in that same base frame. Mounting offsets in ``cfg`` convert Link7 to TCP and the
    tracker origin to the chosen human wrist reference.  ``mapping_ready`` is an
    explicit choice of simulation mapping and base transform, not a claim that
    an anatomical bone axis was calibrated.  TP and each arm must be enabled
    explicitly after input recovery.
    """
    def __init__(self, b_from_w=(0., 0., 0., 1.), *, control_side='right',
                 mapping_ready=False, config=None, translation_scale=.8,
                 input_filter_tau_s=.04, upper_reference=DIRECTION_REFERENCE,
                 adaptive_filter=None, max_tracking_distance=.15):
        if config is None:
            config = Sat1Config(control_side=control_side, input_filter_tau_s=input_filter_tau_s,
                upper_reference=upper_reference, adaptive_filter=adaptive_filter, **{
                s: replace(_arm_config(s), b_from_w_rotation=tuple(b_from_w),
                           translation_scale=translation_scale,
                           max_tracking_distance=max_tracking_distance) for s in SIDES})
        self.cfg = config
        self.control_side = config.control_side
        self.mapping_ready = {s: bool(mapping_ready.get(s, False))
                              if isinstance(mapping_ready, dict) else bool(mapping_ready)
                              for s in SIDES}
        self.arms = {s: Sat1ArmState() for s in SIDES}
        self.role_states = {name: RoleState() for names in SIDE_ROLES.values() for name in names}
        self.slots = {}
        self.retired_bindings = set()
        self.retired = set()
        self.retired_sessions = set()
        self.context = None
        self.packet_seq = -1
        self.sent = -math.inf
        self.clock_offset = None
        self.clock = -math.inf
        self.last_packet_at = -math.inf
        self.last_packet = None
        self.common_ready = False
        self.master_enabled = False
        self.robots = {}
        self.robot_directions = {}
        self.robot_upper_orientations = {}
        self.robot_at = -math.inf
        self.phase = 'OFF'
        self.reason = 'TP_OFF'
        self.fault_latched = False
        self.rejects = 0
        self.last_reject = None
        self.events = []
        self._reset_host_time = -math.inf

    @property
    def arm_enabled(self):
        return {s: a.active for s, a in self.arms.items()}

    def _time(self, now):
        if type(now) not in (int, float) or not math.isfinite(now) or now < self.clock:
            self.fault('host_clock_regression')
            return False
        self.clock = float(now)
        return True

    def _event(self, kind, **fields):
        self.events.append(dict(kind=kind, host_monotonic_s=self.clock, **fields))
        # The session recorder can drain events; avoid an unbounded UI-only run.
        if len(self.events) > 2048:
            del self.events[:-2048]

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def _stop_side(self, side, reason):
        a = self.arms[side]
        if a.active:
            self._event('ARM_STOP', side=side, reason=reason)
        a.active = False
        a.human_anchor = a.robot_anchor = a.upper_anchor = a.direction_anchor = None
        a.upper_arm_direction = None
        a.orientation_anchor = a.upper_arm_orientation = None
        a.first_output = False
        a.filtered_human = a.filtered_upper = None
        a.adaptive_filters.clear()
        a.wrist_filter_seq = a.upper_filter_seq = -1
        a.hold = a.desired = self.robots.get(side)
        a.last_goal = a.hold
        a.last_goal_at = self.clock
        a.reason = reason

    def fault(self, reason):
        for side in SIDES:
            self._stop_side(side, reason)
        self.fault_latched = True
        self.phase, self.reason = 'FAULT', reason

    def feedback(self, poses, now, upper_arm_directions=None, source_age=0., *, upper_arm_orientations=None):
        if not self._time(now):
            return False
        try:
            if set(poses) != set(SIDES) or not math.isfinite(source_age) or source_age < 0:
                raise ValueError('incomplete_or_invalid_feedback')
            validated = {s: validate_pose(poses[s]) for s in SIDES}
            directions = ({s: _unit(v) for s, v in upper_arm_directions.items() if s in SIDES}
                          if upper_arm_directions is not None else {})
            orientations = ({s: validate_pose(Pose((0., 0., 0.), v)).orientation
                             for s, v in upper_arm_orientations.items() if s in SIDES}
                            if upper_arm_orientations is not None else {})
        except (ValueError, TypeError):
            self.fault('invalid_sim_feedback')
            return False
        self.robots, self.robot_directions = validated, directions
        self.robot_upper_orientations = orientations
        self.robot_at = now - source_age
        # Defer expiration to step/admission after an atomic physics input sample.
        return True

    update_feedback = feedback

    def set_control_side(self, control_side):
        if self.master_enabled:
            raise ValueError('profile_change_requires_TP_OFF')
        if control_side not in (*SIDES, 'bilateral'):
            raise ValueError('invalid_control_side')
        self.control_side = control_side

    def set_master_enabled(self, enabled, now):
        if not self._time(now):
            return False
        enabled = bool(enabled)
        if enabled != self.master_enabled:
            self.reset_tracker(now)
        self.master_enabled = enabled
        self.phase, self.reason = ('READY', 'WAIT_INPUT') if enabled else ('OFF', 'TP_OFF')
        return True

    def reset_tracker(self, now):
        if not self._time(now):
            return False
        self._reset_host_time = now
        for side in SIDES:
            self._stop_side(side, 'RESET_REQUIRES_NEW_INPUT')
        for rs in self.role_states.values():
            rs.valid_after_seq = rs.sample.complete_pose_seq if rs.sample is not None else -1
            rs.reset_source_cutoff = now - self.clock_offset if self.clock_offset is not None else None
            rs.needs_post_reset_baseline = rs.reset_source_cutoff is None
            rs.sample = None
            rs.deadline = -math.inf
        self.last_packet = None
        self.common_ready = False
        self.fault_latched = False
        self.reason = 'RESET_REQUIRES_NEW_INPUT'
        # Deliberately retain slots/history, packet watermark, context and retired
        # identities.  RST/TP is not a replay-window reset or permission to bind.
        self._event('RESET_TRACKER')
        return True

    def reset_scene(self, now):
        if not self.reset_tracker(now):
            return False
        self.master_enabled = False
        self.phase, self.reason = 'OFF', 'RST'
        return True

    @staticmethod
    def _context(packet):
        return (packet.session_uuid, packet.world_uuid,
                packet.world_calibration_epoch, packet.space_epoch)

    @staticmethod
    def _identity(sample):
        return (sample.slot_id, sample.tracker_index, sample.source_device_id,
                sample.binding_token, sample.binding_revision, sample.logical_role,
                sample.system_role)

    def _reject(self, reason):
        self.rejects += 1
        self.last_reject = reason
        self._event('PACKET_REJECT', reason=reason)
        return False

    @staticmethod
    def _check_order(old, new):
        for field in ('source_observation_seq', 'complete_pose_seq', 'app_read_time',
                      'position_observed_time', 'rotation_observed_time',
                      'complete_pose_time', 'binding_observed_time'):
            if getattr(new, field) < getattr(old, field):
                raise ValueError('observation_regressed:' + field)
        if new.complete_pose_seq == old.complete_pose_seq:
            if new.complete_pose_time != old.complete_pose_time:
                raise ValueError('cached_pose_time_changed')
            if old.pose_valid and new.pose_valid and (
                    new.position_m != old.position_m or new.orientation_xyzw != old.orientation_xyzw):
                raise ValueError('cached_pose_values_changed')
        elif new.complete_pose_time <= old.complete_pose_time:
            raise ValueError('pose_seq_without_new_time')

    def tracker(self, data, now):
        if not self._time(now):
            return False
        try:
            packet = decode_packet(data)
        except (ValueError, TypeError) as exc:
            return self._reject(str(exc))
        return self.receive(packet, now)

    def receive(self, packet, now):
        if not self._time(now):
            return False
        context = self._context(packet)
        session_changed = self.context is not None and context[0] != self.context[0]
        if context in self.retired or context[0] in self.retired_sessions:
            return self._reject('retired_context')
        if not session_changed and self.context is not None and (
                packet.packet_seq <= self.packet_seq or packet.send_monotonic_s < self.sent):
            return self._reject('packet_sequence_or_time_regression')
        if self.context is not None and context != self.context:
            if len(self.retired) >= self.cfg.max_retired_contexts:
                self.fault('context_limit_restart_required')
                return self._reject('context_limit_restart_required')
            self.retired.add(self.context)
            if session_changed:
                self.retired_sessions.add(self.context[0])
            self.fault('common_context_changed')
            self.slots.clear()
            for rs in self.role_states.values():
                rs.sample = rs.identity = None
                rs.deadline = -math.inf
                rs.valid_after_seq = -1
                rs.reset_source_cutoff = None
                rs.needs_post_reset_baseline = False
        if self.context is None or session_changed:
            self.packet_seq, self.sent, self.clock_offset = -1, -math.inf, None
        self.context = context
        self.packet_seq, self.sent = packet.packet_seq, packet.send_monotonic_s
        offset = now - packet.send_monotonic_s
        self.clock_offset = offset if self.clock_offset is None else min(offset, self.clock_offset)
        extra_delay = max(0., offset - self.clock_offset)
        self.last_packet, self.last_packet_at = packet, now
        self.common_ready = packet.common_ready
        if not packet.common_ready:
            self.fault('common_tracking_context_invalid')
        if extra_delay > min(self.cfg.left.pose_timeout, self.cfg.right.pose_timeout):
            self.fault('transport_backlog')
            self.common_ready = False
            return self._reject('transport_backlog')

        bad_slots = set()
        new_complete = set()
        changed_slots = set()
        for sample in packet.roles:
            if not sample.binding_source:
                continue
            key = (packet.session_uuid, self._identity(sample))
            if key in self.retired_bindings:
                bad_slots.add(sample.slot_id)
                continue
            previous = self.slots.get(sample.slot_id)
            changed = previous is not None and self._identity(previous) != self._identity(sample)
            if changed:
                if len(self.retired_bindings) >= self.cfg.max_retired_contexts * 5:
                    self.fault('binding_limit_restart_required')
                    return self._reject('binding_limit_restart_required')
                self.retired_bindings.add((packet.session_uuid, self._identity(previous)))
                changed_slots.add(sample.slot_id)
            try:
                if previous is not None and not changed:
                    self._check_order(previous, sample)
            except ValueError as exc:
                bad_slots.add(sample.slot_id)
                self._reject(str(exc))
                continue
            if previous is None or changed or sample.complete_pose_seq > previous.complete_pose_seq:
                new_complete.add(sample.slot_id)
            self.slots[sample.slot_id] = sample

        for side in SIDES:
            for label in SIDE_ROLES[side]:
                rs = self.role_states[label]
                sample = packet.role(label)
                if sample is None or sample.slot_id in bad_slots:
                    rs.sample = None
                    rs.deadline = -math.inf
                    self._stop_side(side, label + ('_CONFLICT' if len(packet.roles_for(label)) > 1 else '_MISSING'))
                    continue
                identity = self._identity(sample)
                if (rs.identity is not None and rs.identity != identity) or sample.slot_id in changed_slots:
                    self._stop_side(side, label + '_REBIND')
                    rs.valid_after_seq = -1
                    # A new source may restart its observation counter, but a
                    # rebind within this headset clock must not bypass the
                    # reset's requirement for observations after the reset.
                rs.identity = identity
                rs.sample = sample
                if rs.needs_post_reset_baseline:
                    rs.valid_after_seq = sample.complete_pose_seq
                    rs.reset_source_cutoff = sample.complete_pose_time
                    rs.needs_post_reset_baseline = False
                if sample.slot_id in new_complete and sample.ready:
                    source_age = packet.send_monotonic_s - min(sample.app_read_time,
                        sample.position_observed_time, sample.rotation_observed_time, sample.complete_pose_time)
                    rs.deadline = now + getattr(self.cfg, side).pose_timeout - source_age - extra_delay
                    rs.last_new_received = now
                elif not sample.ready:
                    rs.deadline = -math.inf
            a = self.arms[side]
            a.sample = self.role_states[SIDE_ROLES[side][0]].sample
            a.upper_sample = self.role_states[SIDE_ROLES[side][1]].sample
            if a.sample is not None and a.sample.ready:
                a.human = compose(_pose(a.sample), getattr(self.cfg, side).tracker_from_human)
        self._expire(now)
        return True

    def readiness(self, side, now=None):
        if side not in SIDES:
            raise ValueError('invalid_side')
        now = self.clock if now is None else now
        reason = None
        cfg = getattr(self.cfg, side)
        if not self.master_enabled:
            reason = 'TP_OFF'
        elif self.control_side not in (side, 'bilateral'):
            reason = 'PROFILE_BLOCKED'
        elif not self.mapping_ready[side]:
            reason = 'MAPPING_NOT_CONFIRMED'
        elif not self.common_ready:
            reason = 'COMMON_NOT_READY'
        elif side not in self.robots or not 0 <= now - self.robot_at <= cfg.feedback_timeout:
            reason = 'SIM_FEEDBACK_STALE'
        elif side not in self.robot_directions:
            reason = 'SIM_ARM_DIRECTION_MISSING'
        elif self.cfg.upper_reference == ORIENTATION_REFERENCE and side not in self.robot_upper_orientations:
            reason = 'SIM_ARM_ORIENTATION_MISSING'
        else:
            for label in SIDE_ROLES[side]:
                rs = self.role_states[label]
                if rs.sample is None:
                    reason = label + ('_CONFLICT' if self.last_packet is not None
                                      and len(self.last_packet.roles_for(label)) > 1 else '_MISS')
                elif not rs.sample.ready:
                    reason = label + '_INVALID'
                elif now > rs.deadline:
                    reason = label + '_STALE'
                elif rs.sample.complete_pose_seq <= rs.valid_after_seq or (
                        rs.reset_source_cutoff is not None and min(rs.sample.position_observed_time,
                        rs.sample.rotation_observed_time, rs.sample.complete_pose_time) <= rs.reset_source_cutoff):
                    reason = label + '_PRE_RESET'
                if reason:
                    break
            if reason is None:
                wrist, upper = (self.role_states[n].sample for n in SIDE_ROLES[side])
                if abs(wrist.complete_pose_time - upper.complete_pose_time) > self.cfg.pair_skew_s + 1e-9:
                    reason = 'PAIR_TIME_SKEW'
        details = []
        if reason == 'COMMON_NOT_READY':
            if self.last_packet is None:
                details = ['WAIT_TRACKER_PACKET']
            else:
                details = list(self.last_packet.common_issues) or ['TRANSPORT_BACKLOG']
        label = reason or 'READY'
        return {'ready': reason is None, 'reason': label,
                'display_reason': label + (' [' + '/'.join(details) + ']' if details else ''),
                'details': details,
                'common_flags': self.last_packet.flags if self.last_packet else None,
                'world_status': self.last_packet.world_status if self.last_packet else None,
                'side': side, 'active': self.arms[side].active}

    def can_enable(self, side, now=None):
        return self.readiness(side, now)['ready']

    def set_arm_enabled(self, side, enabled, now=None):
        if side not in SIDES:
            raise ValueError('invalid_side')
        now = self.clock if now is None else now
        if not self._time(now):
            return False
        if not enabled:
            self._stop_side(side, 'OPERATOR_OFF')
            return True
        status = self.readiness(side, now)
        if not status['ready']:
            self._stop_side(side, status['reason'])
            self.reason = status['reason']
            self._event('ARM_ENABLE_REJECT', side=side, reason=status['reason'],
                        details=status['details'], common_flags=status['common_flags'],
                        world_status=status['world_status'])
            return False
        a, cfg = self.arms[side], getattr(self.cfg, side)
        if a.active:
            return True
        a.human_anchor = a.human
        a.robot_anchor = compose(self.robots[side], cfg.link7_from_tcp)
        a.upper_anchor = _pose(a.upper_sample).orientation
        a.direction_anchor = self.robot_directions[side]
        a.upper_arm_direction = a.direction_anchor
        a.orientation_anchor = (self.robot_upper_orientations[side]
                                if self.cfg.upper_reference == ORIENTATION_REFERENCE else None)
        a.upper_arm_orientation = a.orientation_anchor
        a.filtered_human = a.human
        a.filtered_upper = _pose(a.upper_sample)
        a.adaptive_filters = {}
        if self.cfg.adaptive_filter is not None:
            for name, pose in (('wrist', a.filtered_human), ('upper', a.filtered_upper)):
                f = AdaptivePoseFilter(**self.cfg.adaptive_filter)
                f.reset(pose)
                a.adaptive_filters[name] = f
        a.wrist_filter_seq = a.sample.complete_pose_seq
        a.upper_filter_seq = a.upper_sample.complete_pose_seq
        a.wrist_filter_at = a.upper_filter_at = now
        a.hold = a.desired = a.last_goal = self.robots[side]
        a.last_goal_at = now
        a.input_goal_at = a.sample.complete_pose_time
        a.first_output = a.active = True
        a.reason = 'FOLLOWING'
        self.fault_latched = False
        self.phase, self.reason = 'ACTIVE', side + '_ENGAGED'
        self._event('ARM_ENGAGE', side=side,
                    wrist_pose_seq=a.sample.complete_pose_seq, upper_pose_seq=a.upper_sample.complete_pose_seq)
        return True

    def _expire(self, now):
        for side, a in self.arms.items():
            if a.active:
                status = self.readiness(side, now)
                if not status['ready']:
                    self._stop_side(side, status['reason'])

    def _filtered_inputs(self, side, now):
        a = self.arms[side]
        for name, sample, target in (
                ('wrist', a.sample, a.human),
                ('upper', a.upper_sample, _pose(a.upper_sample))):
            if sample.complete_pose_seq == getattr(a, name + '_filter_seq'):
                continue
            field = 'filtered_human' if name == 'wrist' else 'filtered_upper'
            old = getattr(a, field)
            dt = max(0., now - getattr(a, name + '_filter_at'))
            tau = self.cfg.input_filter_tau_s
            alpha = 1. if tau == 0 or old is None else -math.expm1(-dt / tau)
            value = target if old is None else bounded_pose_step(old, target,
                alpha * position_distance(old, target), alpha * angle_between(old, target))
            if name in a.adaptive_filters:
                value = a.adaptive_filters[name].update(target, dt)
            setattr(a, field, value)
            setattr(a, name + '_filter_seq', sample.complete_pose_seq)
            setattr(a, name + '_filter_at', now)

    def step(self, now, *, emit_goal=True):
        if not self._time(now):
            return Sat1Decision(self.phase, self.reason)
        self._expire(now)
        goals, directions, orientations, limited = {}, {}, {}, {}
        for side, a in self.arms.items():
            if not a.active:
                continue
            cfg = getattr(self.cfg, side)
            try:
                self._filtered_inputs(side, now)
                tcp = relative_target(a.human_anchor, a.filtered_human, a.robot_anchor,
                                      cfg.b_from_w_rotation, cfg.translation_scale)
                target = compose(tcp, inverse(cfg.link7_from_tcp))
                if cfg.relative_workspace_enabled and (
                    position_distance(tcp, a.robot_anchor) > cfg.max_translation
                    or angle_between(tcp, a.robot_anchor) > cfg.max_rotation):
                    self._stop_side(side, 'RELATIVE_WORKSPACE_LIMIT')
                    continue
                if position_distance(target, self.robots[side]) > cfg.max_tracking_distance:
                    self._stop_side(side, 'TRACKING_DISTANCE_LIMIT')
                    continue
                a.desired = target
                delta = quaternion_multiply(a.filtered_upper.orientation,
                                            quaternion_inverse(a.upper_anchor))
                mapped = quaternion_multiply(quaternion_multiply(cfg.b_from_w_rotation, delta),
                                              quaternion_inverse(cfg.b_from_w_rotation))
                a.upper_arm_direction = _unit(rotate(mapped, a.direction_anchor))
                if a.orientation_anchor is not None:
                    a.upper_arm_orientation = quaternion_multiply(mapped, a.orientation_anchor)
                if emit_goal:
                    dt = min(max(now - a.last_goal_at, 0.), cfg.max_output_dt)
                    goal = self.robots[side] if a.first_output else bounded_pose_step(
                        a.last_goal, target, cfg.max_linear_speed * dt, cfg.max_angular_speed * dt)
                    goals[side] = goal
                    directions[side] = a.direction_anchor if a.first_output else a.upper_arm_direction
                    if a.orientation_anchor is not None:
                        orientations[side] = a.orientation_anchor if a.first_output else a.upper_arm_orientation
                    limited[side] = position_distance(goal, target) > 1e-8 or angle_between(goal, target) > 1e-8
                    a.last_goal, a.last_goal_at = goal, now
                    a.first_output = False
            except (ValueError, ArithmeticError):
                self._stop_side(side, 'INVALID_MAPPED_TARGET')
        any_active = any(a.active for a in self.arms.values())
        if any_active:
            self.phase, self.reason = 'ACTIVE', 'FOLLOWING'
        elif not self.master_enabled:
            self.phase, self.reason = 'OFF', 'TP_OFF'
        else:
            self.phase = 'READY' if any(self.can_enable(s, now) for s in SIDES) else 'HOLD'
            self.reason = ';'.join(s + ':' + self.arms[s].reason for s in SIDES)
        return Sat1Decision(self.phase, self.reason, goals or None, directions, limited,
                            upper_arm_orientations=orientations)
