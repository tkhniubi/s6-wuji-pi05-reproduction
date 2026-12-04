"""Deterministic no-I/O clutch state machine; hardware calls belong to the ROS shell."""
from dataclasses import dataclass, field
import math

from .transforms import (Pose, identity_pose, validate_pose, compose, inverse,
                         relative_target, position_distance, angle_between,
                         bounded_pose_step)


@dataclass(frozen=True)
class Config:
    arm: str = 'right'
    tracker_index: int = 0
    reported_serial: str = ''
    pose_timeout: float = .25
    clutch_timeout: float = .25
    feedback_timeout: float = .25
    fsm_timeout: float = 1.0
    service_timeout: float = 12.0
    translation_scale: float = 1.0
    b_from_w_rotation: tuple = (0., 0., 0., 1.)
    tracker_from_human: Pose = field(default_factory=identity_pose)
    link7_from_tcp: Pose = field(default_factory=identity_pose)
    relative_workspace_enabled: bool = True  # Legacy default; formal control disables it.
    max_translation: float = .25
    max_rotation: float = 1.0
    max_linear_speed: float = .3
    max_angular_speed: float = 1.0
    max_tracking_distance: float = .15
    max_output_dt: float = .02  # No large catch-up budget after a scheduling gap.
    restart_after_release: bool = True
    input_rate_policy: str = 'stop'  # Control profile uses warn; output stays bounded.
    recover_on_repress: bool = False

    def __post_init__(self):
        if self.arm not in ('left', 'right') or type(self.tracker_index) is not int or not 0 <= self.tracker_index <= 4:
            raise ValueError('invalid arm or explicit tracker index')
        for name in ('pose_timeout', 'clutch_timeout', 'feedback_timeout', 'fsm_timeout',
                     'service_timeout', 'translation_scale', 'max_translation', 'max_rotation',
                     'max_linear_speed', 'max_angular_speed', 'max_tracking_distance', 'max_output_dt'):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError('invalid positive configuration: ' + name)
        validate_pose(Pose((0., 0., 0.), self.b_from_w_rotation))
        validate_pose(self.tracker_from_human)
        validate_pose(self.link7_from_tcp)
        if self.input_rate_policy not in ('stop', 'warn'):
            raise ValueError('input_rate_policy must be stop or warn')
        if type(self.recover_on_repress) is not bool:
            raise ValueError('recover_on_repress must be boolean')
        if type(self.relative_workspace_enabled) is not bool:
            raise ValueError('relative_workspace_enabled must be boolean')


@dataclass
class Decision:
    phase: str
    reason: str
    goal: Pose | None = None
    request_stop: bool = False
    request_start: bool = False
    output_limited: bool = False
    output_diagnostics: dict | None = None


class Engine:
    """Initial RUN must be entered by operator. Only an acknowledged own pause
    may restart, after normal release or a configured recoverable input fault.

    Fault reset never enables hardware. Released->pressed edge required, including
    after a process restart; a continuously held button cannot establish an anchor.
    """
    RECOVERABLE_INPUT_FAULTS = frozenset({
        'invalid_tracker_reference', 'invalid_clutch',
        'input_feedback_or_fsm_timeout', 'target_rate_limit', 'relative_workspace_limit',
    })

    def __init__(self, config=Config()):
        self.cfg = config
        self.phase, self.reason = 'WAIT_RELEASE', 'startup_release_required'
        self.context, self.retired = None, set()
        self.packet_seq = self.pose_seq = self.clutch_seq = -1
        self.pose_time = self.clutch_time = -1.0
        self.pose_deadline = self.clutch_deadline = -1.0
        self.human = self.robot = None
        self.robot_at = self.fsm_at = -math.inf
        self.fsm = 'UNKNOWN'
        self.pressed = False
        self.clutch_valid = False
        self.release_seen = False
        self.fault_latched = False
        self.fault_recoverable = False
        self.fault_needs_stop = False
        self.fault_stop_confirmed = False
        self.fault_pose_seq = -1
        self.stop_pending = self.start_pending = False
        self.stop_ack = self.start_ack = False
        self.operation_at = -math.inf
        self.human_anchor = self.robot_anchor = None
        self.last_goal = None
        self.last_goal_at = -math.inf
        self.desired_goal = None
        self.input_goal_at = -math.inf
        self.first_goal_pending = False
        self.rate_diagnostics = None
        self.input_rate_warning_count = 0
        self.last_input_rate_warning = None
        self.new_pose = False
        self.clock = -math.inf
        self.normal_release = False

    def _time(self, now):
        if not math.isfinite(now) or now < self.clock:
            self.fault('local_clock_regression')
            return False
        self.clock = now
        return True

    def update_feedback(self, pose, now, source_age=0.0):
        if self._time(now):
            self._expire(now)
            if not math.isfinite(source_age) or not 0 <= source_age <= self.cfg.feedback_timeout:
                self.fault('stale_feedback_source')
                return
            self.robot, self.robot_at = validate_pose(pose), now - source_age

    def update_fsm(self, state, now):
        if self._time(now):
            self._expire(now)
            self.fsm, self.fsm_at = state.split(':', 1)[0].strip(), now
            if self.fault_latched and self.fsm == 'ERROR':
                self.fault_recoverable = False
                self.reason = 'backend_ERROR_requires_manual_recovery'

    def _fresh(self, now):
        return (self.human is not None and self.robot is not None and self.clutch_valid
                and now <= self.pose_deadline and now <= self.clutch_deadline
                and 0 <= now - self.robot_at <= self.cfg.feedback_timeout
                and 0 <= now - self.fsm_at <= self.cfg.fsm_timeout)

    def _stop(self, reason, fault):
        was_moving = self.phase in ('ACTIVE', 'STARTING', 'STOPPING')
        owned_pause = (self.phase == 'PAUSED' and self.normal_release
                       and self.stop_ack and self.fsm == 'IDLE')
        self.start_pending = False
        self.reason = reason
        self.release_seen = False
        self.last_goal = None
        self.desired_goal = None
        self.first_goal_pending = self.new_pose = False
        if fault:
            recoverable = reason in self.RECOVERABLE_INPUT_FAULTS
            if not self.fault_latched:
                self.fault_recoverable = recoverable
                self.fault_needs_stop = was_moving or owned_pause
                self.fault_stop_confirmed = not was_moving
            else:
                # A later transient input failure cannot hide a harder fault.
                self.fault_recoverable = self.fault_recoverable and recoverable
            self.fault_pose_seq = self.pose_seq
            self.fault_latched = True
        if was_moving:
            if self.phase != 'STOPPING':
                self.stop_pending = True
                self.stop_ack = False
                self.operation_at = self.clock
            self.phase = 'STOPPING'
            self.normal_release = not fault and not self.fault_latched
        else:
            self.phase = 'FAULT' if self.fault_latched else 'WAIT_RELEASE'

    def fault(self, reason):
        self._stop(reason, True)

    def can_recover_on_repress(self, now):
        return (self.cfg.recover_on_repress and self.phase == 'FAULT'
                and self.fault_latched and self.fault_recoverable
                and self.fault_stop_confirmed and self._fresh(now)
                and self.pose_seq > self.fault_pose_seq
                and self.fsm in ('IDLE', 'WAITING'))

    def _clear_fault_latch(self):
        self.fault_latched = self.fault_recoverable = False
        self.fault_needs_stop = self.fault_stop_confirmed = False

    def receive(self, packet, now):
        if not self._time(now):
            return
        self._expire(now)  # A fresh packet cannot hide a gap that already elapsed.
        if (packet.tracker_index != self.cfg.tracker_index
                or packet.intended_role != self.cfg.arm + '_wrist'
                or self.cfg.reported_serial and packet.reported_serial != self.cfg.reported_serial):
            self.fault('device_binding_mismatch')
            return
        # Invalid runtime sentinel IDs must not retire an otherwise valid source.
        if not packet.reference_valid:
            self.fault('invalid_tracker_reference')
            return
        if packet.clutch is not None and not packet.clutch.valid:
            self.clutch_valid = False
            self.fault('invalid_clutch')
            return
        controller = packet.clutch.source_device_id if packet.clutch else None
        context = packet.context + (controller,)
        if context in self.retired:
            self.fault('retired_context')
            return
        if context != self.context:
            if self.context is not None:
                if len(self.retired) >= 64:
                    self.fault('too_many_context_changes_restart_required')
                    return
                self.retired.add(self.context)
                self.fault('context_changed')
            self.context = context
            self.packet_seq = self.pose_seq = self.clutch_seq = -1
            self.pose_time = self.clutch_time = -1.
            self.pose_deadline = self.clutch_deadline = -1.
            self.release_seen = False
        if packet.packet_seq <= self.packet_seq:
            self.fault('out_of_order_packet')
            return
        self.packet_seq = packet.packet_seq
        if not packet.reference_valid:
            self.fault('invalid_tracker_reference')
            return
        if packet.pose_seq < self.pose_seq or packet.pose_observed_time < self.pose_time:
            self.fault('out_of_order_pose')
            return
        if packet.pose_seq > self.pose_seq and packet.pose_observed_time > self.pose_time:
            self.pose_seq, self.pose_time = packet.pose_seq, packet.pose_observed_time
            self.human = compose(Pose(packet.position, packet.orientation), self.cfg.tracker_from_human)
            self.pose_deadline = now + self.cfg.pose_timeout - packet.source_age_s
            self.new_pose = True
        clutch = packet.clutch
        if clutch is None:
            self.clutch_valid = False
            self.reason = 'pose_only_040_no_clutch'
            return
        if not clutch.valid:
            self.clutch_valid = False
            self.fault('invalid_clutch')
            return
        if clutch.sample_seq < self.clutch_seq or clutch.sample_time < self.clutch_time:
            self.fault('out_of_order_clutch')
            return
        if clutch.sample_seq == self.clutch_seq or clutch.sample_time == self.clutch_time:
            if clutch.pressed != self.pressed:
                self.fault('button_changed_without_new_sample')
            elif self.phase == 'ACTIVE':
                self._accept_desired_pose()
            return  # Never renew freshness with a repeated button sample.
        self.clutch_seq, self.clutch_time = clutch.sample_seq, clutch.sample_time
        self.clutch_deadline = now + self.cfg.clutch_timeout - clutch.age_s
        previous = self.pressed
        self.pressed, self.clutch_valid = clutch.pressed, True
        if not self.pressed:
            if self.phase in ('ACTIVE', 'STARTING'):
                self._stop('clutch_released', self.phase == 'STARTING')
            elif self.phase in ('WAIT_RELEASE', 'READY', 'PAUSED') and self._fresh(now):
                self.release_seen = True
                if self.phase == 'WAIT_RELEASE' or self.phase == 'PAUSED' and self.fsm == 'RUN':
                    self.phase, self.reason = 'READY', 'waiting_for_press_and_backend_RUN'
            elif self.can_recover_on_repress(now):
                self.release_seen = True
                self.reason = 'fault_released_press_to_recover'
        elif not previous and self.release_seen and self._fresh(now):
            self.release_seen = False
            if self.fault_latched:
                if not self.can_recover_on_repress(now):
                    return
                # WAITING and startup faults never authorize starting the backend.
                restart = self.fault_needs_stop and self.fsm == 'IDLE'
                self._clear_fault_latch()
                self.phase = 'PAUSED' if restart else 'READY'
            if self.phase == 'READY' and self.fsm == 'RUN':
                self._activate(now)
            elif self.phase == 'PAUSED' and self.fsm == 'IDLE' and self.cfg.restart_after_release:
                self.phase, self.reason = 'STARTING', 'explicit_press_restart_after_own_pause'
                self.start_pending, self.start_ack = True, False
                self.operation_at = now
            else:
                self.reason = 'backend_not_ready_release_and_press_again'
        if self.phase == 'ACTIVE':
            self._accept_desired_pose()

    def _activate(self, now):
        self.human_anchor = self.human
        try:
            self.robot_anchor = compose(self.robot, self.cfg.link7_from_tcp)
        except (ValueError, ArithmeticError):
            self.fault('invalid_anchor_transform')
            return
        self.last_goal = self.robot
        self.last_goal_at = now
        self.desired_goal = self.robot
        self.input_goal_at = self.pose_time
        self.first_goal_pending = True
        self.rate_diagnostics = None
        self.phase, self.reason = 'ACTIVE', 'clutch_engaged'
        self.new_pose = True

    def _accept_desired_pose(self):
        """Validate EACH source sample, not the duration of draining UDP packets.

        Output shaping has a separate receiver-clock budget; using source time
        here never authorizes an accumulated instantaneous robot command jump.
        """
        if self.pose_time <= self.input_goal_at:
            return
        try:
            tcp = relative_target(self.human_anchor, self.human, self.robot_anchor,
                                  self.cfg.b_from_w_rotation, self.cfg.translation_scale)
            candidate = compose(tcp, inverse(self.cfg.link7_from_tcp))
            dt = self.pose_time - self.input_goal_at
            distance = position_distance(candidate, self.desired_goal)
            angle = angle_between(candidate, self.desired_goal)
            self.rate_diagnostics = dict(
                basis='source_observation_interval', dt_s=dt,
                translation_delta_m=distance, rotation_delta_rad=angle,
                linear_speed_m_s=distance/dt, angular_speed_rad_s=angle/dt,
                max_linear_speed_m_s=self.cfg.max_linear_speed,
                max_angular_speed_rad_s=self.cfg.max_angular_speed)
            if (self.cfg.relative_workspace_enabled
                    and (position_distance(tcp, self.robot_anchor) > self.cfg.max_translation
                         or angle_between(tcp, self.robot_anchor) > self.cfg.max_rotation)):
                self.fault('relative_workspace_limit')
            elif (distance > self.cfg.max_linear_speed * dt + 1e-8
                  or angle > self.cfg.max_angular_speed * dt + 1e-8):
                if self.cfg.input_rate_policy == 'stop':
                    self.fault('target_rate_limit')
                else:
                    self.input_rate_warning_count += 1
                    self.last_input_rate_warning = dict(self.rate_diagnostics)
            if self.phase != 'ACTIVE':
                return
            if position_distance(candidate, self.robot) > self.cfg.max_tracking_distance:
                self.fault('tracking_distance_limit')
            else:
                self.desired_goal, self.input_goal_at = candidate, self.pose_time
        except (ValueError, OverflowError, ArithmeticError):
            self.fault('invalid_or_overflowing_transform')

    def _expire(self, now):
        if self.phase in ('READY', 'PAUSED', 'FAULT') and not self._fresh(now):
            self.release_seen = False
        if self.phase in ('ACTIVE', 'STARTING'):
            if not self._fresh(now):
                self.fault('input_feedback_or_fsm_timeout')
            elif self.phase == 'ACTIVE' and self.fsm != 'RUN':
                self.fault('backend_left_RUN')

    def stop_result(self, success, now):
        self._time(now)
        if self.phase != 'STOPPING':
            return
        self.stop_ack = bool(success)
        if not success:
            self.fault('pause_service_failed')

    def start_result(self, success, now):
        self._time(now)
        if self.phase != 'STARTING':
            # Late success may have started backend after release/fault: compensate.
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

    def reset_fault(self, now):
        self._time(now)
        if self.phase != 'FAULT' or self.pressed or not self._fresh(now) or self.fsm not in ('IDLE', 'WAITING'):
            return False
        self._clear_fault_latch()
        self.phase, self.reason = 'WAIT_RELEASE', 'reset_no_automatic_start'
        self.release_seen = False
        return True

    def step(self, now, *, emit_goal=True):
        self._time(now)
        self._expire(now)
        if self.phase in ('STARTING', 'STOPPING') and now - self.operation_at > self.cfg.service_timeout:
            if not self.fault_latched:
                self.fault('service_or_state_ack_timeout')
            self.fault_recoverable = False
            self.reason = 'stop_unconfirmed_use_independent_stop'
        if (self.phase == 'STOPPING' and self.stop_ack and self.fsm_at >= self.operation_at
                and 0 <= now - self.fsm_at <= self.cfg.fsm_timeout and self.fsm in ('IDLE', 'WAITING')):
            can_restart = self.normal_release and not self.fault_latched and self.fsm == 'IDLE'
            self.phase = 'PAUSED' if can_restart else 'FAULT'
            self.fault_stop_confirmed = self.fault_latched
            self.reason = ('paused_release_then_press' if can_restart else
                           'fault_wait_valid_release_then_press'
                           if self.cfg.recover_on_repress and self.fault_recoverable else
                           'fault_reset_required')
            self.release_seen = False  # Require release sample AFTER completion.
        if (self.phase == 'STARTING' and self.start_ack and self.fsm == 'RUN'
                and self.fsm_at >= self.operation_at and self.pressed and self._fresh(now)):
            self._activate(now)
        goal, limited, output_diagnostics = None, False, None
        if self.phase == 'ACTIVE' and emit_goal:
            try:
                distance = position_distance(self.desired_goal, self.last_goal)
                angle = angle_between(self.desired_goal, self.last_goal)
                if position_distance(self.desired_goal, self.robot) > self.cfg.max_tracking_distance:
                    self.fault('tracking_distance_limit')
                elif self.first_goal_pending:
                    # First output stays at actual robot feedback even when later
                    # held samples were drained in the same engagement batch.
                    goal = self.last_goal
                    self.first_goal_pending = False
                    self.last_goal_at = now
                    self.new_pose = False
                elif self.new_pose or distance > 1e-12 or angle > 1e-12:
                    dt = min(max(now - self.last_goal_at, 0.), self.cfg.max_output_dt)
                    if dt > 0:
                        goal = bounded_pose_step(self.last_goal, self.desired_goal,
                                                 self.cfg.max_linear_speed * dt,
                                                 self.cfg.max_angular_speed * dt)
                        limited = (distance > self.cfg.max_linear_speed * dt + 1e-8
                                   or angle > self.cfg.max_angular_speed * dt + 1e-8)
                        output_diagnostics = dict(
                            basis='local_output_interval', elapsed_s=now-self.last_goal_at,
                            budget_dt_s=dt, requested_translation_m=distance,
                            requested_rotation_rad=angle,
                            output_translation_m=position_distance(goal, self.last_goal),
                            output_rotation_rad=angle_between(goal, self.last_goal))
                        self.last_goal, self.last_goal_at = goal, now
                        self.new_pose = False
            except (ValueError, OverflowError, ArithmeticError):
                self.fault('invalid_or_overflowing_transform')
                goal = None
        result = Decision(self.phase, self.reason, goal, self.stop_pending, self.start_pending,
                          limited, output_diagnostics)
        self.stop_pending = self.start_pending = False
        return result
