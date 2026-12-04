"""Pure, fail-closed measurement for rigid-cube rotation inside a Wuji hand.

This is a rigid object task, not Rubik's-cube layer manipulation. Every physics
tick supplies cube and palm link states in world coordinates, with quaternion
order wxyz and velocities at their respective link origins. Online policy flags
are ignored. Hand support here means measured hand contact, absence of floor
contact and a bounded object position; it does not certify a force closure.

The declared axis lives in the PALM frame. After five continuous stable seconds,
one cube-local basis vector is selected once, projected perpendicular to that
axis and its signed angle unwrapped. Signed increments cancel reversals. The
baseline and selected vector never reset between commands. A second cube-local
direction preserves the declared rotation axis and prevents arbitrary tumbling
from becoming credit. Invalid evidence or lost post-baseline support permanently
invalidates the run. Auditing replays raw rows and never consumes online flags.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math


class CubeRotationError(ValueError):
    """Invalid configuration or physical observation."""


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CubeRotationError(f"{label}: expected finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise CubeRotationError(f"{label}: expected finite number") from exc
    if not math.isfinite(result):
        raise CubeRotationError(f"{label}: expected finite number")
    return result


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise CubeRotationError(f"{label}: expected {size} numbers")
    return tuple(_number(item, label) for item in value)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _subtract(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _conjugate(q):
    return (q[0], -q[1], -q[2], -q[3])


def _multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def _rotate(q, v):
    return _multiply(_multiply(q, (0., *v)), _conjugate(q))[1:]


def _angle_between(a, b):
    return math.atan2(math.hypot(*_cross(a, b)), _dot(a, b))


def _rotation_vector(previous, current):
    q = _multiply(current, _conjugate(previous))
    if q[0] < 0.:
        q = tuple(-x for x in q)
    sine = math.hypot(*q[1:])
    if sine < 1e-15:
        return (0., 0., 0.)
    angle = 2.*math.atan2(sine, max(0., q[0]))
    return tuple(angle*x/sine for x in q[1:])


def _state(value, label):
    result = list(_vector(value, 13, label))
    norm = math.hypot(*result[3:7])
    if abs(norm-1.) > 1e-3:
        raise CubeRotationError(f"{label}: quaternion must be unit length")
    result[3:7] = [x/norm for x in result[3:7]]
    return tuple(result)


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
    max_axis_deviation_degrees: float = 45.
    max_step_axis_deviation_degrees: float = 45.
    axis_noise_degrees: float = .05
    min_projection_norm: float = .25

    def __post_init__(self):
        positive = ("dt", "target_degrees", "initial_hold_s", "final_hold_s",
                    "max_palm_distance_m", "max_center_drift_m",
                    "stable_linear_speed_m_s", "stable_angular_speed_rad_s",
                    "stable_palm_linear_speed_m_s", "stable_palm_angular_speed_rad_s",
                    "max_step_degrees", "max_rotation_speed_deg_s",
                    "max_axis_deviation_degrees", "max_step_axis_deviation_degrees",
                    "axis_noise_degrees", "min_projection_norm")
        for name in positive:
            value = _number(getattr(self, name), name)
            if value <= 0.:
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
        if self.max_step_degrees >= 180.:
            raise CubeRotationError("max_step_degrees: must be below 180 for unambiguous unwrap")
        if max(self.max_axis_deviation_degrees, self.max_step_axis_deviation_degrees) >= 90.:
            raise CubeRotationError("axis deviation limits must be below 90 degrees")
        if self.min_projection_norm >= math.sqrt(2./3.):
            raise CubeRotationError("min_projection_norm: too large for automatic local-vector selection")


class CubeRotationTracker:
    """Persistent online accumulator. Construct once per episode, not per action.

    ``update`` accepts a mapping with physics_step, sim_time_s, cube_state_w,
    palm_state_w, hand_contact_force_norm_sum_n and floor_contact_n. The two
    states are [position3, quaternion_wxyz4, linear_velocity3, angular_velocity3].
    The first observation establishes an endpoint and contributes no elapsed
    time. No reset API is exposed; all failure conditions latch permanently.
    """

    def __init__(self, config=None):
        self.config = config or CubeRotationConfig()
        if not isinstance(self.config, CubeRotationConfig):
            raise CubeRotationError("config must be CubeRotationConfig")
        self.records = 0
        self.valid_records = 0
        self.last_step = None
        self.previous = None
        self.baseline_step = None
        self.baseline_position = None
        self.local_tracking_vector = None
        self.local_axis = None
        self.previous_projection = None
        self.stable_ticks = 0
        self.final_ticks = 0
        self.best_stable_ticks = 0
        self.best_final_ticks = 0
        self.signed_rotation_rad = 0.
        self.max_abs_signed_rotation_rad = 0.
        self.max_axis_deviation_rad = 0.
        self.failures = []
        self.integrity_failed = False
        self.phase = "INITIAL_HOLD"
        self.current_supported = False
        self.current_settled = False
        self.target_reached_step = None
        self.passed_step = None

    def _fail(self, reason, *, integrity=False):
        if len(self.failures) < 32:
            self.failures.append(dict(physics_step=self.last_step, reason=reason))
        self.integrity_failed |= integrity
        self.phase = "FAILED"
        self.final_ticks = 0

    def _projection(self, relative_q):
        axis = self.config.axis_palm
        vector = _rotate(relative_q, self.local_tracking_vector)
        projected = tuple(v-_dot(vector, axis)*a for v, a in zip(vector, axis))
        norm = math.hypot(*projected)
        if norm < self.config.min_projection_norm:
            raise CubeRotationError("tracking_vector_projection_degenerate")
        return tuple(v/norm for v in projected)

    def update(self, row):
        cfg = self.config
        expected_step = cfg.first_physics_step + self.records
        self.records += 1
        self.current_supported = self.current_settled = False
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
            derived_values = (*relative_q, *relative_position, *relative_linear, *relative_angular)
            if not all(math.isfinite(value) for value in derived_values):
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
        current = dict(cube=cube, palm=palm, relative_q=relative_q,
                       relative_position=relative_position, supported=supported, api_settled=api_settled)
        self.previous = current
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
            if self.stable_ticks*cfg.dt + 1e-12 >= cfg.initial_hold_s:
                self.baseline_step = step
                self.baseline_position = relative_position
                bases = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
                self.local_tracking_vector = min(bases, key=lambda vector:
                    abs(_dot(_rotate(relative_q, vector), cfg.axis_palm)))
                self.local_axis = _rotate(_conjugate(relative_q), cfg.axis_palm)
                self.previous_projection = self._projection(relative_q)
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
        if deviation > math.radians(cfg.max_axis_deviation_degrees)+1e-10:
            self._fail("declared_rotation_axis_deviation")
            return self.summary()
        axial_step = abs(_dot(relative_rotation, cfg.axis_palm))
        off_axis_step = math.hypot(*_subtract(relative_rotation,
            tuple(_dot(relative_rotation, cfg.axis_palm)*v for v in cfg.axis_palm)))
        if off_axis_step > (math.radians(cfg.axis_noise_degrees)
                            + axial_step*math.tan(math.radians(cfg.max_step_axis_deviation_degrees))):
            self._fail("rotation_step_axis_deviation")
            return self.summary()
        try:
            projection = self._projection(relative_q)
        except CubeRotationError as exc:
            self._fail(str(exc), integrity=True)
            return self.summary()
        increment = math.atan2(_dot(cfg.axis_palm, _cross(self.previous_projection, projection)),
                               _dot(self.previous_projection, projection))
        if abs(increment) > max_step+1e-10:
            self._fail("ambiguous_projection_angle_step", integrity=True)
            return self.summary()
        self.previous_projection = projection
        previously_reached = abs(self.signed_rotation_rad)+1e-10 >= math.radians(cfg.target_degrees)
        self.signed_rotation_rad += increment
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
        """JSON-serializable online result, also returned by terminal replay."""
        cfg = self.config
        result = ("NOT_VERIFIED" if self.integrity_failed or not self.records else
                  "FAIL" if self.failures else "PASS" if self.phase == "PASS" else "NOT_ACHIEVED")
        return dict(schema="direct_cube_rotation_v1", task="rigid_cube_in_hand_rotation",
                    task_result=result, trace_integrity="FAIL" if self.integrity_failed else
                    "PASS" if self.records else "NOT_VERIFIED", phase=self.phase,
                    config=asdict(cfg), records=self.records, valid_records=self.valid_records,
                    last_physics_step=self.last_step, baseline_physics_step=self.baseline_step,
                    tracking_cube_local_vector=self.local_tracking_vector,
                    signed_rotation_deg=math.degrees(self.signed_rotation_rad),
                    net_turns=self.signed_rotation_rad/(2.*math.pi),
                    max_abs_signed_rotation_deg=math.degrees(self.max_abs_signed_rotation_rad),
                    max_axis_deviation_deg=math.degrees(self.max_axis_deviation_rad),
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
    """Independently replay raw observations; ignore all stored online summaries.

    Completeness is enforced from ``first_physics_step`` with no missing ticks.
    This function only handles physical evidence, not command provenance, asset
    identity or proof that a particular model made each policy decision.
    """
    tracker = CubeRotationTracker(config)
    for row in rows:
        tracker.update(row)
    return tracker.summary()
