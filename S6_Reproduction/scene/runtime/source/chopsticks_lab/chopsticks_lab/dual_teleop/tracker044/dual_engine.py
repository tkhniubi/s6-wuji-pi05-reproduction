"""Pure dual-arm coordinator. One global backend, two independent anchors.

Normal single-side release latches that side's current feedback as a fixed hold
destination; its outgoing target returns with the same bounded step policy.
Both releases or any input/backend fault request ONE global pause. This is not
proof of physical deceleration, collision avoidance, or independent safety axes.
"""
from dataclasses import dataclass, field
import math

from .engine import Config
from .dual_protocol import SIDES
from .transforms import (compose, inverse, relative_target, validate_pose,
                         position_distance, angle_between, bounded_pose_step)


def arm_config(side):
    return Config(arm=side, translation_scale=.8, max_linear_speed=.9,
                  max_angular_speed=3., input_rate_policy='warn',
                  recover_on_repress=True, relative_workspace_enabled=False)


@dataclass(frozen=True)
class DualConfig:
    left: Config = field(default_factory=lambda: arm_config('left'))
    right: Config = field(default_factory=lambda: arm_config('right'))
    expected_left_tracker_index: int = -1
    expected_right_tracker_index: int = -1

    def __post_init__(self):
        for side in SIDES:
            if getattr(self, side).arm != side:
                raise ValueError('side configuration mismatch')
            index = getattr(self, 'expected_' + side + '_tracker_index')
            if type(index) is not int or not -1 <= index <= 4:
                raise ValueError('tracker index must be -1 (system role) or 0..4')
        if (self.expected_left_tracker_index >= 0
                and self.expected_left_tracker_index == self.expected_right_tracker_index):
            raise ValueError('both arms cannot bind the same tracker index')


@dataclass
class ArmState:
    sample: object = None
    history: object = None
    binding: tuple | None = None
    pose_deadline: float = -math.inf
    clutch_deadline: float = -math.inf
    human: object = None
    active: bool = False
    release_seen: bool = False
    human_anchor: object = None
    robot_anchor: object = None
    hold: object = None
    desired: object = None
    last_goal: object = None
    last_goal_at: float = -math.inf
    input_goal_at: float = -math.inf
    input_warnings: int = 0
    last_input_warning: dict | None = None
    generation_changes: int = 0
    source_changes: int = 0


@dataclass
class DualDecision:
    phase: str
    reason: str
    goals: dict | None = None
    request_stop: bool = False
    request_start: bool = False
    limited: dict = field(default_factory=dict)


class DualEngine:
    RECOVERABLE = frozenset({'invalid_tracker_reference', 'invalid_clutch',
                            'input_timeout', 'transport_delay', 'target_rate_limit'})

    def __init__(self, config=None):
        self.cfg = config or DualConfig()
        self.arms = {side: ArmState() for side in SIDES}
        self.phase, self.reason = 'WAIT_RELEASE', 'startup_both_released_required'
        self.context, self.retired = None, set()
        self.packet_seq, self.sent = -1, -1.
        self.clock_offset = None
        self.clock = self.robot_at = self.fsm_at = -math.inf
        self.robots, self.fsm = {}, 'UNKNOWN'
        self.fault_latched = self.fault_recoverable = self.fault_needs_stop = False
        self.fault_stop_confirmed = False
        self.stop_pending = self.start_pending = self.stop_ack = self.start_ack = False
        self.operation_at = -math.inf
        self.normal_release = False
        self.pending_sides = set()
        self.first_output = False

    @property
    def release_seen(self):
        return all(a.release_seen for a in self.arms.values())

    @release_seen.setter
    def release_seen(self, value):
        for arm in self.arms.values():
            arm.release_seen = value

    def _time(self, now):
        if not math.isfinite(now) or now < self.clock:
            self.fault('local_clock_regression')
            return False
        self.clock = now
        return True

    def update_feedback(self, poses, now, source_age=0.):
        if not self._time(now):
            return
        self._expire(now)
        if (set(poses) != set(SIDES) or not math.isfinite(source_age)
                or not 0 <= source_age <= min(self.cfg.left.feedback_timeout, self.cfg.right.feedback_timeout)):
            self.fault('stale_or_incomplete_feedback')
            return
        self.robots = {s: validate_pose(poses[s]) for s in SIDES}
        self.robot_at = now-source_age

    def update_fsm(self, state, now):
        if self._time(now):
            self._expire(now)
            self.fsm, self.fsm_at = state.split(':', 1)[0].strip(), now
            if self.fault_latched and self.fsm == 'ERROR':
                self.fault_recoverable = False
                self.reason = 'backend_ERROR_requires_manual_recovery'

    def _feedback_fresh(self, now):
        return (set(self.robots) == set(SIDES)
                and 0 <= now-self.robot_at <= min(self.cfg.left.feedback_timeout, self.cfg.right.feedback_timeout)
                and 0 <= now-self.fsm_at <= min(self.cfg.left.fsm_timeout, self.cfg.right.fsm_timeout))

    def _fresh(self, now):
        return self._feedback_fresh(now) and all(
            a.sample is not None and a.sample.valid and a.sample.clutch_valid
            and now <= a.pose_deadline and now <= a.clutch_deadline for a in self.arms.values())

    def _stop(self, reason, fault):
        moving = self.phase in ('ACTIVE', 'STARTING', 'STOPPING')
        owned = self.phase == 'PAUSED' and self.normal_release and self.stop_ack and self.fsm == 'IDLE'
        self.start_pending = False
        self.pending_sides.clear()
        self.release_seen = False
        for a in self.arms.values():
            a.active = False
            a.human_anchor = a.robot_anchor = None
        if fault:
            recoverable = reason in self.RECOVERABLE
            if not self.fault_latched:
                self.fault_recoverable = recoverable
                self.fault_needs_stop = moving or owned
                self.fault_stop_confirmed = not moving
                self.reason = reason
            elif self.fault_recoverable or not recoverable:
                self.fault_recoverable = self.fault_recoverable and recoverable
                self.reason = reason
            self.fault_latched = True
        else:
            self.reason = reason
        if moving:
            if self.phase != 'STOPPING':
                self.stop_pending, self.stop_ack = True, False
                self.operation_at = self.clock
            self.phase = 'STOPPING'
            self.normal_release = not fault and not self.fault_latched
        else:
            self.phase = 'FAULT' if self.fault_latched else 'WAIT_RELEASE'

    def fault(self, reason):
        self._stop(reason, True)

    def _clear_fault(self):
        self.fault_latched = self.fault_recoverable = self.fault_needs_stop = self.fault_stop_confirmed = False

    def can_recover_on_repress(self, now):
        states = ('IDLE', 'WAITING') if self.fault_needs_stop else ('IDLE', 'WAITING', 'RUN')
        return (self.phase == 'FAULT' and self.fault_recoverable and self.fault_stop_confirmed
                and self.cfg.left.recover_on_repress and self.cfg.right.recover_on_repress
                and self._fresh(now) and self.fsm in states)

    def reset_fault(self, now):
        if (not self._time(now) or self.phase != 'FAULT' or not self._fresh(now)
                or any(a.sample.pressed for a in self.arms.values())
                or self.fsm not in ('IDLE', 'WAITING')
                or self.fault_needs_stop and not self.fault_stop_confirmed):
            return False
        self._clear_fault()
        self.phase, self.reason = 'WAIT_RELEASE', 'reset_no_automatic_start'
        self.release_seen = False
        return True

    @staticmethod
    def _source_identity(binding):
        # generation is an APK lifecycle counter, not physical identity.
        return None if binding is None else (binding[0], binding[1], binding[3])

    def _rebind_sources(self):
        # Adopt the new system roles without carrying over either old anchor.
        # Keep unrelated faults sticky; a rebind is not a general fault reset.
        was_paused = self.phase == 'PAUSED' and self.normal_release and self.stop_ack
        reason = self.reason if self.fault_latched else 'source_changed_release_then_press'
        self._stop(reason, False)
        if was_paused and not self.fault_latched:
            self.phase = 'PAUSED'  # Preserve ownership of our acknowledged pause.

    def _check_order(self, old, new):
        if old is None:
            return
        if (new.source_seq < old.source_seq or new.pose_seq < old.pose_seq
                or new.clutch_seq < old.clutch_seq or new.pose_time < old.pose_time
                or new.position_time < old.position_time or new.rotation_time < old.rotation_time
                or new.read_time < old.read_time or new.clutch_time < old.clutch_time
                or new.role_time < old.role_time):
            raise ValueError('out_of_order_arm_sample')
        if new.pose_seq == old.pose_seq:
            # Unity may observe one component before the other. Ignore that
            # partial pose until a NEW complete pair; do not renew its deadline.
            if (new.pose_time != old.pose_time
                    or new.pose.position != old.pose.position and new.position_time <= old.position_time
                    or new.pose.orientation != old.pose.orientation and new.rotation_time <= old.rotation_time):
                raise ValueError('pose_changed_without_new_sample')
        elif new.pose_time <= old.pose_time:
            raise ValueError('pose_sequence_without_time_progress')
        if new.clutch_seq == old.clutch_seq:
            if new.pressed != old.pressed or new.clutch_time != old.clutch_time:
                raise ValueError('button_changed_without_new_sample')
        elif new.clutch_time <= old.clutch_time:
            raise ValueError('clutch_sequence_without_time_progress')

    def receive(self, packet, now):
        if not self._time(now):
            return
        self._expire(now)
        if not packet.runtime_ready or not all(s.valid for s in packet.arms.values()):
            for side in SIDES:
                self.arms[side].sample = packet.arms[side]
            self.fault('invalid_tracker_reference')
            return
        if not all(s.clutch_valid for s in packet.arms.values()):
            for side in SIDES:
                self.arms[side].sample = packet.arms[side]
            self.fault('invalid_clutch')
            return
        if packet.context in self.retired:
            self.fault('retired_context')
            return
        if packet.context != self.context:
            if self.context is not None:
                if len(self.retired) >= 64:
                    self.fault('too_many_context_changes_restart_required')
                    return
                self.retired.add(self.context)
                self.fault('context_changed')
            self.context = packet.context
            self.packet_seq, self.sent, self.clock_offset = -1, -1., None
            for a in self.arms.values():
                a.history = a.sample = a.binding = None
                a.pose_deadline = a.clutch_deadline = -math.inf
                a.release_seen = False
        if packet.seq <= self.packet_seq or packet.sent < self.sent:
            self.fault('out_of_order_packet')
            return
        self.packet_seq, self.sent = packet.seq, packet.sent
        offset = now-packet.sent
        self.clock_offset = offset if self.clock_offset is None else min(self.clock_offset, offset)
        # Difference of clock intervals, not an assumption that clocks are synced.
        if offset-self.clock_offset > min(self.cfg.left.pose_timeout, self.cfg.right.pose_timeout):
            self.fault('transport_delay')
            return
        source_changes = set()
        try:
            for side in SIDES:
                a, sample = self.arms[side], packet.arms[side]
                expected = getattr(self.cfg, 'expected_' + side + '_tracker_index')
                if expected >= 0 and sample.tracker_index != expected:
                    raise ValueError('configured_tracker_binding_mismatch')
                if a.binding is not None and self._source_identity(sample.binding) != self._source_identity(a.binding):
                    source_changes.add(side)
                # Only an actual new source has a new sample history. A changed
                # generation alone must not bypass ordering/freshness checks.
                self._check_order(None if side in source_changes else a.history, sample)
        except ValueError as exc:
            self.fault(str(exc))
            return
        if source_changes:
            self._rebind_sources()
        for side in SIDES:
            a, sample = self.arms[side], packet.arms[side]
            if a.binding is None or side in source_changes:
                if a.binding is not None:
                    a.source_changes += 1
                a.history = None
                a.pose_deadline = a.clutch_deadline = -math.inf
                a.release_seen = False
            elif sample.generation != a.binding[2]:
                a.generation_changes += 1  # Diagnostic only: no new FAULT/pause.
            a.binding = sample.binding
        edges = {}
        for side in SIDES:
            a, sample, cfg = self.arms[side], packet.arms[side], getattr(self.cfg, side)
            old = a.history
            new_pose = old is None or sample.pose_seq > old.pose_seq
            new_button = old is None or sample.clutch_seq > old.clutch_seq
            if new_pose:
                a.human = compose(sample.pose, cfg.tracker_from_human)
                a.pose_deadline = now+cfg.pose_timeout-sample.pose_age
            if new_button:
                a.clutch_deadline = now+cfg.clutch_timeout-sample.clutch_age
            edges[side] = (new_button, bool(new_button and sample.pressed and (old is None or not old.pressed)))
            a.sample = a.history = sample
        if not self._fresh(now):
            return
        # Process BOTH release edges before any new engagement in this datagram.
        for side in SIDES:
            a = self.arms[side]
            if edges[side][0] and not a.sample.pressed:
                if self.phase == 'STARTING' and side in self.pending_sides:
                    self.fault('release_during_start')
                if a.active:
                    a.active = False
                    a.hold = a.desired = self.robots[side]  # LATCH ONCE, not every output tick.
                    self.reason = side + '_released_fixed_hold'
                if self.phase not in ('STOPPING', 'STARTING'):
                    a.release_seen = True
        rising = {s for s in SIDES if edges[s][1] and self.arms[s].release_seen}
        if self.phase == 'FAULT' and rising:
            if not (self.release_seen and self.can_recover_on_repress(now)):
                return
            restart = self.fault_needs_stop and self.fsm == 'IDLE'
            self._clear_fault()
            self.phase = 'PAUSED' if restart else 'READY'
        if self.phase in ('WAIT_RELEASE', 'READY'):
            if self.phase == 'READY' or self.release_seen:
                self.phase, self.reason = 'READY', 'waiting_for_press_and_backend_RUN'
        if self.phase == 'PAUSED' and self.fsm == 'RUN' and rising and self.release_seen:
            self.phase = 'READY'  # Operator explicitly restarted; still needs edge.
        if rising and self.phase in ('READY', 'ACTIVE'):
            if self.fsm == 'RUN':
                self._engage(rising, now)
            else:
                for side in rising:
                    self.arms[side].release_seen = False
                self.reason = 'backend_not_ready_release_and_press_again'
        elif rising and self.phase == 'PAUSED' and self.fsm == 'IDLE' and self.release_seen:
            if self.cfg.left.restart_after_release and self.cfg.right.restart_after_release:
                self.pending_sides = set(rising)
                for side in rising:
                    self.arms[side].release_seen = False
                self.phase, self.reason = 'STARTING', 'explicit_press_restart_after_own_pause'
                self.start_pending, self.start_ack, self.operation_at = True, False, now
        elif rising and self.phase == 'STARTING':
            self.pending_sides.update(rising)
            for side in rising:
                self.arms[side].release_seen = False
        if self.phase == 'ACTIVE':
            if not any(a.active for a in self.arms.values()):
                self._stop('both_clutches_released', False)
            else:
                self._accept_desired()

    def _engage(self, sides, now):
        if self.phase != 'ACTIVE':
            for side, a in self.arms.items():
                a.hold = a.desired = a.last_goal = self.robots[side]
                a.last_goal_at = now
            self.first_output = True
        for side in sides:
            a, cfg = self.arms[side], getattr(self.cfg, side)
            a.human_anchor = a.human
            a.robot_anchor = compose(self.robots[side], cfg.link7_from_tcp)
            a.desired = self.robots[side]
            a.input_goal_at = a.sample.pose_time
            a.active, a.release_seen = True, False
        self.phase, self.reason = 'ACTIVE', 'independent_clutches_engaged'

    def _accept_desired(self):
        try:
            for side, a in self.arms.items():
                if not a.active or a.sample.pose_time <= a.input_goal_at:
                    continue
                cfg = getattr(self.cfg, side)
                tcp = relative_target(a.human_anchor, a.human, a.robot_anchor,
                                      cfg.b_from_w_rotation, cfg.translation_scale)
                target = compose(tcp, inverse(cfg.link7_from_tcp))
                dt = a.sample.pose_time-a.input_goal_at
                distance, angle = position_distance(target, a.desired), angle_between(target, a.desired)
                if (cfg.relative_workspace_enabled and
                        (position_distance(tcp, a.robot_anchor) > cfg.max_translation
                         or angle_between(tcp, a.robot_anchor) > cfg.max_rotation)):
                    self.fault('relative_workspace_limit')
                    return
                if distance > cfg.max_linear_speed*dt+1e-8 or angle > cfg.max_angular_speed*dt+1e-8:
                    if cfg.input_rate_policy == 'stop':
                        self.fault('target_rate_limit')
                        return
                    a.input_warnings += 1
                    a.last_input_warning = dict(dt_s=dt, linear_m_s=distance/dt, angular_rad_s=angle/dt)
                if position_distance(target, self.robots[side]) > cfg.max_tracking_distance:
                    self.fault('tracking_distance_limit:' + side)
                    return
                a.desired, a.input_goal_at = target, a.sample.pose_time
        except (ValueError, ArithmeticError):
            self.fault('invalid_or_overflowing_transform')

    def _expire(self, now):
        if self.phase in ('READY', 'WAIT_RELEASE', 'PAUSED', 'FAULT') and not self._fresh(now):
            self.release_seen = False
        if self.phase in ('ACTIVE', 'STARTING'):
            if not self._feedback_fresh(now):
                self.fault('feedback_or_fsm_timeout')
            elif not self._fresh(now):
                self.fault('input_timeout')
            elif self.phase == 'ACTIVE' and self.fsm != 'RUN':
                self.fault('backend_left_RUN')

    def stop_result(self, success, now):
        if self._time(now) and self.phase == 'STOPPING':
            self.stop_ack = bool(success)
            if not success:
                self.fault('pause_service_failed')

    def start_result(self, success, now):
        if not self._time(now):
            return
        if self.phase != 'STARTING':
            if success:
                self.fault_latched, self.stop_pending, self.stop_ack = True, True, False
                self.fault_recoverable, self.fault_stop_confirmed = False, False
                self.fault_needs_stop = True
                self.phase, self.reason = 'STOPPING', 'late_start_compensating_pause'
                self.operation_at = now
            return
        if success:
            self.start_ack = True
        else:
            self.fault('start_service_failed')

    def step(self, now, *, emit_goal=True):
        self._time(now)
        self._expire(now)
        timeout = min(self.cfg.left.service_timeout, self.cfg.right.service_timeout)
        if self.phase in ('STOPPING', 'STARTING') and now-self.operation_at > timeout:
            self.fault('service_or_state_ack_timeout')
            self.reason = 'stop_unconfirmed_use_independent_stop'
        if (self.phase == 'STOPPING' and self.stop_ack and self.fsm_at >= self.operation_at
                and 0 <= now-self.fsm_at <= min(self.cfg.left.fsm_timeout, self.cfg.right.fsm_timeout)
                and self.fsm in ('IDLE', 'WAITING')):
            normal = self.normal_release and not self.fault_latched and self.fsm == 'IDLE'
            self.phase = 'FAULT' if self.fault_latched else 'PAUSED' if normal else 'WAIT_RELEASE'
            self.fault_stop_confirmed = self.fault_latched
            self.reason = ('fault_wait_valid_release_then_press_or_reset' if self.fault_latched
                           else 'paused_release_then_press' if normal else 'backend_WAITING_requires_operator_RUN')
            self.release_seen = False
        if (self.phase == 'STARTING' and self.start_ack and self.fsm == 'RUN'
                and self.fsm_at >= self.operation_at and self._fresh(now)
                and self.pending_sides and all(self.arms[s].sample.pressed for s in self.pending_sides)):
            self._engage(self.pending_sides, now)
            self.pending_sides.clear()
        goals, limited = None, {}
        if self.phase == 'ACTIVE' and emit_goal:
            try:
                candidate = {}
                for side, a in self.arms.items():
                    cfg = getattr(self.cfg, side)
                    if position_distance(a.desired, self.robots[side]) > cfg.max_tracking_distance:
                        self.fault('tracking_distance_limit:' + side)
                        break
                    dt = min(max(now-a.last_goal_at, 0.), cfg.max_output_dt)
                    candidate[side] = a.last_goal if self.first_output else bounded_pose_step(
                        a.last_goal, a.desired, cfg.max_linear_speed*dt, cfg.max_angular_speed*dt)
                    limited[side] = (position_distance(candidate[side], a.desired) > 1e-8
                                     or angle_between(candidate[side], a.desired) > 1e-8)
                if self.phase == 'ACTIVE':
                    goals = candidate
                    for side, target in goals.items():
                        self.arms[side].last_goal, self.arms[side].last_goal_at = target, now
                    self.first_output = False
            except (ValueError, ArithmeticError):
                self.fault('invalid_or_overflowing_transform')
        decision = DualDecision(self.phase, self.reason, goals, self.stop_pending, self.start_pending, limited)
        self.stop_pending = self.start_pending = False
        return decision
