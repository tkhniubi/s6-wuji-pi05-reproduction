"""Version 2 of the pure rigid-cube rotation measurement, independent of policy.

An episode first requires five continuously stable seconds of supported contact.
A cube-local basis vector is then selected ONCE and projected perpendicular to
the declared palm axis. Its signed azimuth is unwrapped, so reversals cancel and
whole-hand rotation cannot earn credit. Sideways rotation is diagnostic only.

Projection winding is undefined near the axis. Such intervals PAUSE measurement,
without failing the physical task. Each interruption discards the current
eligible winding segment: a subsequent valid endpoint anchors a fresh segment,
and only its next continuous interval earns credit. Thus hidden reverse motion
cannot be combined with visible forward arcs to manufacture two turns. Neither
the original hold baseline nor the selected local vector is reset. Success
requires +/-720 degrees in ONE observable segment, then two stable seconds.
The sum over interrupted segments is diagnostic and never an acceptance value.

The interpolation guard checks the shortest rotation between successive poses;
no finite-rate pose trace proves arbitrary unsampled motion. Per-tick rotation
and angular-speed bounds reject gross aliasing. Malformed evidence, floor contact
or lost post-baseline support still latch failure. This schema does not alter or
reinterpret any v1 result, and support is not a force-closure certificate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math

from .direct_cube_rotation import (
    CubeRotationError, _angle_between, _conjugate, _cross, _dot, _multiply,
    _number, _rotate, _rotation_vector, _state, _subtract, _vector,
)


def _interval_projection_norm(previous_q, rotation_vector, vector, axis):
    """Minimum projection norm along the endpoint shortest-rotation arc.

    Under Rodrigues' formula the axial coordinate is A*cos(t)+B*sin(t)+C.
    Its endpoints and interior extrema give the exact minimum projected norm.
    This also detects a singularity crossed BETWEEN two valid endpoints.
    """
    start = _rotate(previous_q, vector)
    angle = math.hypot(*rotation_vector)
    if angle < 1e-15:
        return math.sqrt(max(0., 1.-min(1., _dot(axis, start)**2)))
    direction = tuple(value/angle for value in rotation_vector)
    constant = _dot(axis, direction)*_dot(direction, start)
    cosine = _dot(axis, start)-constant
    sine = _dot(axis, _cross(direction, start))
    candidates = [0., angle]
    extremum = math.atan2(sine, cosine)
    for offset in range(-2, 3):
        candidate = extremum+offset*math.pi
        if 0. < candidate < angle:
            candidates.append(candidate)
    largest = max(abs(cosine*math.cos(t)+sine*math.sin(t)+constant) for t in candidates)
    return math.sqrt(max(0., 1.-min(1., largest**2)))


@dataclass(frozen=True)
class CubeRotationConfig:
    dt: float = 1./240.
    axis_palm: tuple = (1., 0., 0.)
    target_degrees: float = 720.
    initial_hold_s: float = 5.
    final_hold_s: float = 2.
    first_physics_step: int = 1
    min_hand_contact_n: float = .02
    max_floor_contact_n: float = 1e-6
    max_palm_distance_m: float = .25
    max_center_drift_m: float = .08
    relative_x_bounds_m: tuple = (-.15, .15)
    relative_y_bounds_m: tuple = (-.04, .27)
    relative_z_bounds_m: tuple = (-.06, .18)
    stable_linear_speed_m_s: float = .03
    stable_angular_speed_rad_s: float = .5
    stable_palm_linear_speed_m_s: float = .002
    stable_palm_angular_speed_rad_s: float = .02
    max_step_degrees: float = 45.
    max_rotation_speed_deg_s: float = 1080.
    min_projection_norm: float = .25
    max_projection_step_degrees: float = 90.

    def __post_init__(self):
        for name in ("dt", "target_degrees", "initial_hold_s", "final_hold_s",
                     "max_palm_distance_m", "max_center_drift_m",
                     "stable_linear_speed_m_s", "stable_angular_speed_rad_s",
                     "stable_palm_linear_speed_m_s", "stable_palm_angular_speed_rad_s",
                     "max_step_degrees", "max_rotation_speed_deg_s",
                     "min_projection_norm", "max_projection_step_degrees"):
            if _number(getattr(self, name), name) <= 0.:
                raise CubeRotationError(f"{name}: must be positive")
        for name in ("min_hand_contact_n", "max_floor_contact_n"):
            if _number(getattr(self, name), name) < 0.:
                raise CubeRotationError(f"{name}: must be nonnegative")
        if type(self.first_physics_step) is not int or self.first_physics_step < 0:
            raise CubeRotationError("first_physics_step: expected nonnegative integer")
        axis = _vector(self.axis_palm, 3, "axis_palm")
        if not math.isclose(math.hypot(*axis), 1., abs_tol=1e-9, rel_tol=0.):
            raise CubeRotationError("axis_palm: must be unit length")
        object.__setattr__(self, "axis_palm", axis)
        for name in ("relative_x_bounds_m", "relative_y_bounds_m", "relative_z_bounds_m"):
            bounds = _vector(getattr(self, name), 2, name)
            if bounds[0] >= bounds[1]:
                raise CubeRotationError(f"{name}: bounds must increase")
            object.__setattr__(self, name, bounds)
        for name in ("max_step_degrees", "max_projection_step_degrees"):
            if getattr(self, name) >= 180.:
                raise CubeRotationError(f"{name}: must be below 180 for unambiguous unwrap")
        if self.min_projection_norm >= math.sqrt(2./3.):
            raise CubeRotationError("min_projection_norm: too large for automatic local-vector selection")


class CubeRotationTracker:
    """One persistent tracker per episode; raw-row interface matches v1.

    Required fields: physics_step, sim_time_s, cube_state_w, palm_state_w,
    hand_contact_force_norm_sum_n, floor_contact_n. States contain position3,
    quaternion_wxyz4, linear_velocity3 and angular_velocity3. Online summary or
    policy flags are ignored. Every duration counts intervals, not sample rows.
    """

    def __init__(self, config=None):
        self.config = config or CubeRotationConfig()
        if not isinstance(self.config, CubeRotationConfig):
            raise CubeRotationError("config must be v2 CubeRotationConfig")
        self.records = self.valid_records = 0
        self.last_step = self.previous = None
        self.baseline_step = self.baseline_position = None
        self.local_tracking_vector = self.local_axis = None
        self.previous_projection = None
        self.stable_ticks = self.final_ticks = 0
        self.best_stable_ticks = self.best_final_ticks = 0
        self.signed_rotation_rad = self.max_abs_signed_rotation_rad = 0.
        self.observed_signed_rotation_rad = 0.
        self.max_axis_deviation_rad = self.max_step_axis_deviation_rad = 0.
        self.off_axis_path_rad = 0.
        self.projection_norm = self.interval_projection_norm = None
        self.projection_counting = False
        self.projection_pause_count = self.projection_paused_ticks = 0
        self.rotation_segment = 0
        self.segment_baseline_step = None
        self.interrupted_rotation_segments = []
        self.last_projection_pause_reason = None
        self.projection_interrupted = False
        self.failures = []
        self.integrity_failed = False
        self.phase = "INITIAL_HOLD"
        self.current_supported = self.current_settled = False
        self.target_reached_step = self.passed_step = None

    def _fail(self, reason, *, integrity=False):
        if len(self.failures) < 32:
            self.failures.append(dict(physics_step=self.last_step, reason=reason))
        self.integrity_failed |= integrity
        self.phase = "FAILED"
        self.final_ticks = 0

    def _projection(self, relative_q):
        vector = _rotate(relative_q, self.local_tracking_vector)
        axial = _dot(vector, self.config.axis_palm)
        projected = tuple(v-axial*a for v, a in zip(vector, self.config.axis_palm))
        self.projection_norm = math.hypot(*projected)
        if self.projection_norm < self.config.min_projection_norm:
            return None
        return tuple(v/self.projection_norm for v in projected)

    def _pause_projection(self, reason):
        if not self.projection_interrupted:
            self.projection_pause_count += 1
            # Bounded diagnostic history; raw observations remain authoritative.
            if len(self.interrupted_rotation_segments) < 64:
                self.interrupted_rotation_segments.append(dict(
                    rotation_segment=self.rotation_segment,
                    baseline_physics_step=self.segment_baseline_step,
                    interrupted_physics_step=self.last_step,
                    signed_rotation_deg=math.degrees(self.signed_rotation_rad),
                    reason=reason))
        self.projection_interrupted = True
        self.projection_paused_ticks += 1
        self.last_projection_pause_reason = reason
        self.previous_projection = None
        self.segment_baseline_step = None
        self.signed_rotation_rad = 0.
        self.final_ticks = 0
        self.phase = "PROJECTION_PAUSED"

    def update(self, row):
        cfg = self.config
        expected_step = cfg.first_physics_step+self.records
        self.records += 1
        self.current_supported = self.current_settled = self.projection_counting = False
        try:
            if not isinstance(row, Mapping):
                raise CubeRotationError("row must be a mapping")
            step = row["physics_step"]
            if type(step) is not int or step != expected_step:
                raise CubeRotationError(f"nonconsecutive physics_step: expected {expected_step}")
            self.last_step = step
            sim_time = _number(row["sim_time_s"], "sim_time_s")
            if not math.isclose(sim_time, step*cfg.dt, rel_tol=0., abs_tol=1e-8):
                raise CubeRotationError("sim_time_s disagrees with physics_step")
            cube = _state(row["cube_state_w"], "cube_state_w")
            palm = _state(row["palm_state_w"], "palm_state_w")
            hand = _number(row["hand_contact_force_norm_sum_n"], "hand contact")
            floor = _number(row["floor_contact_n"], "floor contact")
            if min(hand, floor) < 0.:
                raise CubeRotationError("contact magnitudes must be nonnegative")
            relative_q = _multiply(_conjugate(palm[3:7]), cube[3:7])
            displacement = _subtract(cube[:3], palm[:3])
            relative_position = _rotate(_conjugate(palm[3:7]), displacement)
            relative_linear = _subtract(_subtract(cube[7:10], palm[7:10]),
                                        _cross(palm[10:13], displacement))
            relative_angular = _subtract(cube[10:13], palm[10:13])
            if not all(math.isfinite(value) for value in
                       (*relative_q, *relative_position, *relative_linear, *relative_angular)):
                raise CubeRotationError("nonfinite relative state")
        except (KeyError, CubeRotationError) as exc:
            self._fail(f"invalid_observation: {exc}", integrity=True)
            return self.summary()
        self.valid_records += 1
        if self.phase == "FAILED":
            return self.summary()
        if floor > cfg.max_floor_contact_n:
            self._fail("floor_contact")
            return self.summary()
        supported = (hand > cfg.min_hand_contact_n
                     and math.hypot(*relative_position) < cfg.max_palm_distance_m
                     and all(low < value < high for value, (low, high) in zip(relative_position,
                         (cfg.relative_x_bounds_m, cfg.relative_y_bounds_m, cfg.relative_z_bounds_m))))
        self.current_supported = supported
        if self.baseline_step is not None:
            if not supported:
                self._fail("hand_support_lost")
                return self.summary()
            if math.hypot(*_subtract(relative_position, self.baseline_position)) > cfg.max_center_drift_m:
                self._fail("cube_center_left_grasp_region")
                return self.summary()
        previous = self.previous
        api_settled = (max(math.hypot(*relative_linear), math.hypot(*cube[7:10])) < cfg.stable_linear_speed_m_s
                       and max(math.hypot(*relative_angular), math.hypot(*cube[10:13])) < cfg.stable_angular_speed_rad_s
                       and math.hypot(*palm[7:10]) < cfg.stable_palm_linear_speed_m_s
                       and math.hypot(*palm[10:13]) < cfg.stable_palm_angular_speed_rad_s)
        self.previous = dict(cube=cube, palm=palm, relative_q=relative_q,
                             relative_position=relative_position, supported=supported,
                             api_settled=api_settled)
        if previous is None:
            return self.summary()
        relative_rotation = _rotation_vector(previous["relative_q"], relative_q)
        relative_step_angle = math.hypot(*relative_rotation)
        derived_relative_linear = math.hypot(*_subtract(relative_position, previous["relative_position"]))/cfg.dt
        derived_cube_linear = math.hypot(*_subtract(cube[:3], previous["cube"][:3]))/cfg.dt
        derived_palm_linear = math.hypot(*_subtract(palm[:3], previous["palm"][:3]))/cfg.dt
        derived_cube_angular = math.hypot(*_rotation_vector(previous["cube"][3:7], cube[3:7]))/cfg.dt
        derived_palm_angular = math.hypot(*_rotation_vector(previous["palm"][3:7], palm[3:7]))/cfg.dt
        derived_speeds = (derived_relative_linear, derived_cube_linear, derived_palm_linear,
                          derived_cube_angular, derived_palm_angular, relative_step_angle/cfg.dt)
        if not all(math.isfinite(value) for value in derived_speeds):
            self._fail("nonfinite_pose_difference", integrity=True)
            return self.summary()
        linear_speed = max(math.hypot(*relative_linear), math.hypot(*cube[7:10]),
                           math.hypot(*palm[7:10]), *derived_speeds[:3])
        angular_speed = max(math.hypot(*relative_angular), math.hypot(*cube[10:13]),
                            math.hypot(*palm[10:13]), *derived_speeds[3:])
        settled = (supported and previous["supported"] and api_settled and previous["api_settled"]
                   and linear_speed < cfg.stable_linear_speed_m_s
                   and angular_speed < cfg.stable_angular_speed_rad_s
                   and derived_palm_linear < cfg.stable_palm_linear_speed_m_s
                   and derived_palm_angular < cfg.stable_palm_angular_speed_rad_s)
        self.current_settled = settled
        if self.baseline_step is None:
            self.stable_ticks = self.stable_ticks+1 if settled else 0
            self.best_stable_ticks = max(self.best_stable_ticks, self.stable_ticks)
            if self.stable_ticks*cfg.dt+1e-12 >= cfg.initial_hold_s:
                self.baseline_step = step
                self.baseline_position = relative_position
                bases = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
                self.local_tracking_vector = min(bases, key=lambda vector:
                    abs(_dot(_rotate(relative_q, vector), cfg.axis_palm)))
                self.local_axis = _rotate(_conjugate(relative_q), cfg.axis_palm)
                self.previous_projection = self._projection(relative_q)
                self.rotation_segment = 1
                self.segment_baseline_step = step
                self.phase = "ROTATING"
            return self.summary()
        max_step = min(math.radians(cfg.max_step_degrees),
                       math.radians(cfg.max_rotation_speed_deg_s)*cfg.dt)
        if (relative_step_angle > max_step+1e-10
                or math.hypot(*relative_angular) > math.radians(cfg.max_rotation_speed_deg_s)+1e-10):
            self._fail("ambiguous_or_excessive_rotation_step", integrity=True)
            return self.summary()
        deviation = _angle_between(_rotate(relative_q, self.local_axis), cfg.axis_palm)
        self.max_axis_deviation_rad = max(self.max_axis_deviation_rad, deviation)
        axial_step = _dot(relative_rotation, cfg.axis_palm)
        off_axis_step = math.hypot(*_subtract(relative_rotation,
                                             tuple(axial_step*v for v in cfg.axis_palm)))
        self.max_step_axis_deviation_rad = max(self.max_step_axis_deviation_rad,
                                               math.atan2(off_axis_step, abs(axial_step)))
        self.off_axis_path_rad += off_axis_step
        projection = self._projection(relative_q)
        self.interval_projection_norm = _interval_projection_norm(
            previous["relative_q"], relative_rotation, self.local_tracking_vector, cfg.axis_palm)
        if projection is None:
            self._pause_projection("tracking_vector_projection_degenerate")
            return self.summary()
        if self.previous_projection is None:
            # This endpoint only establishes the new segment. No recovery jump.
            self.previous_projection = projection
            self.rotation_segment += 1
            self.segment_baseline_step = step
            self.projection_interrupted = False
            self.phase = "ROTATING"
            return self.summary()
        if self.interval_projection_norm < cfg.min_projection_norm:
            self._pause_projection("tracking_vector_interval_projection_degenerate")
            return self.summary()
        # Azimuth speed is bounded by orientation speed / projection radius.
        # Even a physical arc below pi can wind more than pi when tilted; its
        # endpoint atan2 alone would then silently choose the wrong winding.
        if relative_step_angle/self.interval_projection_norm >= math.pi-1e-10:
            self._pause_projection("ambiguous_projection_path")
            return self.summary()
        increment = math.atan2(_dot(cfg.axis_palm, _cross(self.previous_projection, projection)),
                               _dot(self.previous_projection, projection))
        if abs(increment) > math.radians(cfg.max_projection_step_degrees)+1e-10:
            self._pause_projection("ambiguous_projection_angle_step")
            return self.summary()
        self.previous_projection = projection
        self.projection_counting = True
        previously_reached = abs(self.signed_rotation_rad)+1e-10 >= math.radians(cfg.target_degrees)
        self.signed_rotation_rad += increment
        self.observed_signed_rotation_rad += increment
        self.max_abs_signed_rotation_rad = max(self.max_abs_signed_rotation_rad,
                                              abs(self.signed_rotation_rad))
        reached = abs(self.signed_rotation_rad)+1e-10 >= math.radians(cfg.target_degrees)
        if reached and self.target_reached_step is None:
            self.target_reached_step = step
        self.final_ticks = self.final_ticks+1 if reached and previously_reached and settled else 0
        self.best_final_ticks = max(self.best_final_ticks, self.final_ticks)
        self.phase = "FINAL_HOLD" if reached else "ROTATING"
        if self.final_ticks*cfg.dt+1e-12 >= cfg.final_hold_s:
            self.phase = "PASS"
            if self.passed_step is None:
                self.passed_step = step
        return self.summary()

    def summary(self):
        cfg = self.config
        result = ("NOT_VERIFIED" if self.integrity_failed or not self.records else
                  "FAIL" if self.failures else "PASS" if self.phase == "PASS" else "NOT_ACHIEVED")
        return dict(schema="direct_cube_rotation_v2", task="rigid_cube_in_hand_rotation",
                    task_result=result, trace_integrity="FAIL" if self.integrity_failed else
                    "PASS" if self.records else "NOT_VERIFIED", phase=self.phase,
                    config=asdict(cfg), records=self.records, valid_records=self.valid_records,
                    last_physics_step=self.last_step, baseline_physics_step=self.baseline_step,
                    tracking_cube_local_vector=self.local_tracking_vector,
                    signed_rotation_deg=math.degrees(self.signed_rotation_rad),
                    net_turns=self.signed_rotation_rad/(2.*math.pi),
                    max_abs_signed_rotation_deg=math.degrees(self.max_abs_signed_rotation_rad),
                    max_axis_deviation_deg=math.degrees(self.max_axis_deviation_rad),
                    max_step_axis_deviation_deg=math.degrees(self.max_step_axis_deviation_rad),
                    off_axis_path_deg=math.degrees(self.off_axis_path_rad),
                    observed_signed_rotation_deg=math.degrees(self.observed_signed_rotation_rad),
                    rotation_measurement="signed projected azimuth in one continuous observable segment",
                    interrupted_segments_are_acceptance_credit=False,
                    axis_deviation_is_diagnostic_only=True,
                    projection_norm=self.projection_norm,
                    interval_projection_norm=self.interval_projection_norm,
                    projection_counting=self.projection_counting,
                    projection_pause_count=self.projection_pause_count,
                    projection_paused_ticks=self.projection_paused_ticks,
                    last_projection_pause_reason=self.last_projection_pause_reason,
                    rotation_segment=self.rotation_segment,
                    segment_baseline_physics_step=self.segment_baseline_step,
                    interrupted_rotation_segments=[dict(item) for item in self.interrupted_rotation_segments],
                    interrupted_segment_records_truncated=(self.projection_pause_count
                                                           > len(self.interrupted_rotation_segments)),
                    initial_hold_s=self.stable_ticks*cfg.dt,
                    best_initial_hold_s=self.best_stable_ticks*cfg.dt,
                    final_hold_s=self.final_ticks*cfg.dt,
                    best_final_hold_s=self.best_final_ticks*cfg.dt,
                    initial_hold_result="PASS" if self.baseline_step is not None else "NOT_ACHIEVED",
                    target_reached_physics_step=self.target_reached_step,
                    passed_physics_step=self.passed_step,
                    supported=self.current_supported, settled=self.current_settled,
                    failures=[dict(item) for item in self.failures],
                    support_definition="continuous measured hand contact, no floor contact, bounded palm-relative position")


def audit_cube_rotation_trace(rows, config=None):
    """Replay every raw tick under v2; online results never contribute evidence."""
    tracker = CubeRotationTracker(config)
    for row in rows:
        tracker.update(row)
    return tracker.summary()
