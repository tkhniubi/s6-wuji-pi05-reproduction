"""Pure measured acceptance for tabletop grasp, lift and hold.

The object must first rest on the table for a continuous 0.5 s. Success then
requires its entire collision geometry to clear the tabletop by 5 cm, contacts
on two distinct fingers, no table/floor/mount support, and a continuous 2 s
settled hold. Palm support alone cannot qualify. No rotation objective, angular
axis constraint, controller, simulator or hardware code lives in this module.

World states are [position3, quaternion_wxyz4, linear_velocity3 at link origin,
angular_velocity3]. Geometry vertices are in that same object link frame.
Ordinary loss of qualifying contact or stationarity resets the final timer and
allows recovery. Actual floor contact, a deep fall, malformed evidence, or an
explicitly reported runtime object pose write/attachment permanently fails.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math


class GraspMetricError(ValueError):
    """Malformed grasp configuration or measured evidence."""


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GraspMetricError(f"{label}: expected finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise GraspMetricError(f"{label}: expected finite number") from exc
    if not math.isfinite(value):
        raise GraspMetricError(f"{label}: expected finite number")
    return value


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise GraspMetricError(f"{label}: expected {size} numbers")
    return tuple(_number(v, label) for v in value)


def _subtract(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _conjugate(q):
    return (q[0], -q[1], -q[2], -q[3])


def _multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def _rotate(q, v):
    return _multiply(_multiply(q, (0., *v)), _conjugate(q))[1:]


def _angle(a, b):
    q = _multiply(b, _conjugate(a))
    return 2.*math.atan2(math.hypot(*q[1:]), abs(q[0]))


def _state(value, label):
    value = list(_vector(value, 13, label))
    norm = math.hypot(*value[3:7])
    if abs(norm-1.) > 1e-3:
        raise GraspMetricError(f"{label}: expected unit quaternion")
    value[3:7] = [v/norm for v in value[3:7]]
    return tuple(value)


def _observed_state(row, prefix):
    canonical, alias = prefix+"_state_w13", prefix+"_state_w"
    key = canonical if canonical in row else alias
    result = _state(row[key], key)
    if canonical in row and alias in row and _state(row[alias], alias) != result:
        raise GraspMetricError(f"{canonical} and {alias} disagree")
    return result


def _vertices(value):
    if not isinstance(value, (tuple, list)) or not 4 <= len(value) <= 4096:
        raise GraspMetricError("object_vertices_local_m: expected 4 to 4096 vertices")
    vertices = tuple(_vector(v, 3, "object vertex") for v in value)
    # Reject geometry which cannot represent a three-dimensional collision hull.
    vectors = [_subtract(v, vertices[0]) for v in vertices[1:]]
    first = next((v for v in vectors if math.hypot(*v) > 1e-12), None)
    normal = next((_cross(first, v) for v in vectors
                   if first is not None and math.hypot(*_cross(first, v)) > 1e-12), None)
    if normal is None or not any(abs(_dot(normal, v)) > 1e-15 for v in vectors):
        raise GraspMetricError("object_vertices_local_m: vertices must span three dimensions")
    return vertices


def _minimum_z(state, vertices):
    return state[2]+min(_rotate(state[3:7], vertex)[2] for vertex in vertices)


def object_min_z_from_state(object_state_w, object_vertices_local_m):
    """Recompute the lowest collision-hull vertex, including object orientation.

    For a hollow cup, provide vertices of every component collider in one common
    link frame. The union's lowest height equals the minimum over all vertices;
    this does not replace a cup's collision geometry with a solid convex hull.
    """
    result = _minimum_z(_state(object_state_w, "object_state_w"), _vertices(object_vertices_local_m))
    if not math.isfinite(result):
        raise GraspMetricError("nonfinite transformed object geometry")
    return result


_CUBE_VERTICES = tuple((x, y, z) for x in (-.0225, .0225)
                       for y in (-.0225, .0225) for z in (-.0225, .0225))


@dataclass(frozen=True)
class GraspMetricConfig:
    dt: float = 1./240.
    object_vertices_local_m: tuple = _CUBE_VERTICES
    table_top_z_m: float = .40
    initial_support_s: float = .5
    lift_clearance_m: float = .05
    final_hold_s: float = 2.
    first_physics_step: int = 1
    table_path: str = "/World/Table"
    floor_path: str = "/World/CatchFloor"
    expected_contact_paths: tuple = ()
    mount_body_names: tuple = ("r_mount", "platform_base", "roll_carrier")
    min_table_contact_n: float = .02
    min_finger_group_contact_n: float = .02
    max_external_contact_n: float = 1e-6
    min_z_measurement_tolerance_m: float = 1e-6
    initial_table_height_tolerance_m: float = .005
    initial_x_bounds_m: tuple = (-.30, .30)
    initial_y_bounds_m: tuple = (-.20, .40)
    drop_below_table_m: float = .05
    max_palm_distance_m: float = .25
    stable_object_linear_speed_m_s: float = .03
    stable_object_angular_speed_rad_s: float = .5
    stable_palm_linear_speed_m_s: float = .01
    stable_palm_angular_speed_rad_s: float = .1

    def __post_init__(self):
        for name in ("dt", "initial_support_s", "lift_clearance_m", "final_hold_s",
                     "min_z_measurement_tolerance_m", "initial_table_height_tolerance_m",
                     "drop_below_table_m", "max_palm_distance_m", "stable_object_linear_speed_m_s",
                     "stable_object_angular_speed_rad_s", "stable_palm_linear_speed_m_s",
                     "stable_palm_angular_speed_rad_s"):
            if _number(getattr(self, name), name) <= 0.:
                raise GraspMetricError(f"{name}: must be positive")
        for name in ("min_table_contact_n", "min_finger_group_contact_n", "max_external_contact_n"):
            if _number(getattr(self, name), name) < 0.:
                raise GraspMetricError(f"{name}: must be nonnegative")
        _number(self.table_top_z_m, "table_top_z_m")
        if type(self.first_physics_step) is not int or self.first_physics_step < 0:
            raise GraspMetricError("first_physics_step: expected nonnegative integer")
        for name in ("table_path", "floor_path"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).startswith("/"):
                raise GraspMetricError(f"{name}: expected absolute prim path")
        if self.table_path == self.floor_path:
            raise GraspMetricError("table_path and floor_path must differ")
        for name in ("initial_x_bounds_m", "initial_y_bounds_m"):
            bounds = _vector(getattr(self, name), 2, name)
            if bounds[0] >= bounds[1]:
                raise GraspMetricError(f"{name}: bounds must increase")
            object.__setattr__(self, name, bounds)
        for name in ("expected_contact_paths", "mount_body_names"):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or any(not isinstance(v, str) or not v for v in values)
                    or len(set(values)) != len(values)):
                raise GraspMetricError(f"{name}: expected distinct nonempty strings")
            object.__setattr__(self, name, tuple(values))
        if self.expected_contact_paths and not {self.table_path, self.floor_path}.issubset(self.expected_contact_paths):
            raise GraspMetricError("expected_contact_paths must include table and floor")
        object.__setattr__(self, "object_vertices_local_m", _vertices(self.object_vertices_local_m))


def _finger_group(path):
    name = path.rsplit("/", 1)[-1]
    for group, prefix in (("thumb", "r_thumb_"), ("index", "r_index_finger_"),
                          ("middle", "r_middle_finger_"), ("ring", "r_ring_finger_"),
                          ("pinky", "r_pinky_")):
        if name.startswith(prefix):
            return group
    return None


class GraspMetricTracker:
    """One persistent tracker per episode; no reset between model actions.

    Required row fields: physics_step, sim_time_s, object_state_w13, palm_state_w13,
    object_min_z_world, contact_force_vectors_on_object_w_n. Optional explicit
    object_runtime_pose_writes and object_attached_to_hand fail when nonzero/true.
    Their absence or zero values cannot prove absence of hidden simulation
    constraints; the worker/episode audit must establish that separately.
    The shorter object_state_w/palm_state_w aliases are accepted; conflicting
    duplicate state fields are rejected.
    """

    def __init__(self, config=None):
        self.config = config or GraspMetricConfig()
        if not isinstance(self.config, GraspMetricConfig):
            raise GraspMetricError("config must be GraspMetricConfig")
        self.records = self.valid_records = 0
        self.last_step = self.initial_support_step = self.passed_step = None
        self.initial_ticks = self.best_initial_ticks = self.final_ticks = self.best_final_ticks = 0
        self.phase = "INITIAL_TABLE_HOLD"
        self.previous = None
        self.integrity_failed = False
        self.failures = []
        self.reasons = ["initial_table_support_not_yet_verified"]
        self.minimum_z = self.clearance = self.palm_distance = None
        self.finger_forces = {}
        self.contact_groups = []
        self.external_forces = {}
        self.speeds = {}
        self.qualifying = self.settled = self.table_supported = False

    def _fail(self, reason, *, integrity=False):
        if len(self.failures) < 32:
            self.failures.append(dict(physics_step=self.last_step, reason=reason))
        self.integrity_failed |= integrity
        self.phase = "FAILED"
        self.final_ticks = 0
        self.qualifying = self.settled = False
        self.reasons = [reason]

    def update(self, row):
        cfg = self.config
        expected_step = cfg.first_physics_step+self.records
        self.records += 1
        try:
            if not isinstance(row, Mapping):
                raise GraspMetricError("row must be a mapping")
            step = row["physics_step"]
            if type(step) is not int or step != expected_step:
                raise GraspMetricError(f"nonconsecutive physics_step: expected {expected_step}")
            self.last_step = step
            if not math.isclose(_number(row["sim_time_s"], "sim_time_s"), step*cfg.dt,
                                rel_tol=0., abs_tol=1e-8):
                raise GraspMetricError("sim_time_s disagrees with physics_step")
            obj = _observed_state(row, "object")
            palm = _observed_state(row, "palm")
            minimum_z = _minimum_z(obj, cfg.object_vertices_local_m)
            measured_z = _number(row["object_min_z_world"], "object_min_z_world")
            if not math.isfinite(minimum_z) or abs(minimum_z-measured_z) > cfg.min_z_measurement_tolerance_m:
                raise GraspMetricError("object_min_z_world disagrees with transformed collision geometry")
            contacts = row["contact_force_vectors_on_object_w_n"]
            if not isinstance(contacts, Mapping) or not {cfg.table_path, cfg.floor_path}.issubset(contacts):
                raise GraspMetricError("contact map must explicitly include table and floor")
            if cfg.expected_contact_paths and set(contacts) != set(cfg.expected_contact_paths):
                raise GraspMetricError("contact map does not match expected body paths")
            if any(not isinstance(path, str) or not path.startswith("/") for path in contacts):
                raise GraspMetricError("contact keys must be absolute prim paths")
            forces = {path: math.hypot(*_vector(v, 3, "contact vector")) for path, v in contacts.items()}
            pose_writes = row.get("object_runtime_pose_writes", 0)
            attached = row.get("object_attached_to_hand", False)
            if type(pose_writes) is not int or pose_writes < 0 or type(attached) is not bool:
                raise GraspMetricError("invalid runtime pose-write/attachment declaration")
            relative_position = _rotate(_conjugate(palm[3:7]), _subtract(obj[:3], palm[:3]))
            relative_q = _multiply(_conjugate(palm[3:7]), obj[3:7])
            relative_linear = _subtract(_subtract(obj[7:10], palm[7:10]),
                                        _cross(palm[10:13], _subtract(obj[:3], palm[:3])))
            relative_angular = _subtract(obj[10:13], palm[10:13])
            if not all(math.isfinite(v) for v in (*forces.values(), *relative_position, *relative_q,
                                                  *relative_linear, *relative_angular)):
                raise GraspMetricError("nonfinite derived state or contact magnitude")
        except (KeyError, GraspMetricError) as exc:
            self._fail(f"invalid_observation: {exc}", integrity=True)
            return self.summary()
        self.valid_records += 1
        if self.phase == "FAILED":
            return self.summary()
        self.minimum_z = minimum_z
        self.clearance = minimum_z-cfg.table_top_z_m
        self.palm_distance = math.hypot(*relative_position)
        self.finger_forces = {group: 0. for group in ("thumb", "index", "middle", "ring", "pinky")}
        mount_force = 0.
        for path, force in forces.items():
            group = _finger_group(path)
            if group is not None:
                self.finger_forces[group] += force
            if path.rsplit("/", 1)[-1] in cfg.mount_body_names:
                mount_force += force
        self.contact_groups = [g for g, force in self.finger_forces.items() if force > cfg.min_finger_group_contact_n]
        self.external_forces = dict(table=forces[cfg.table_path], floor=forces[cfg.floor_path], mount=mount_force)
        if pose_writes or attached:
            self._fail("runtime_object_pose_write" if pose_writes else "object_attached_to_hand")
            return self.summary()
        if forces[cfg.floor_path] > cfg.max_external_contact_n:
            self._fail("floor_contact")
            return self.summary()
        if self.clearance < -cfg.drop_below_table_m:
            self._fail("object_dropped_below_table")
            return self.summary()
        if self.previous is None and not (
                abs(self.clearance) <= cfg.initial_table_height_tolerance_m
                and cfg.initial_x_bounds_m[0] < obj[0] < cfg.initial_x_bounds_m[1]
                and cfg.initial_y_bounds_m[0] < obj[1] < cfg.initial_y_bounds_m[1]):
            self._fail("object_not_initially_at_table")
            return self.summary()
        api = dict(object_linear=math.hypot(*obj[7:10]), object_angular=math.hypot(*obj[10:13]),
                   palm_linear=math.hypot(*palm[7:10]), palm_angular=math.hypot(*palm[10:13]),
                   relative_linear=math.hypot(*relative_linear), relative_angular=math.hypot(*relative_angular))
        endpoint_object_stable = (api["object_linear"] < cfg.stable_object_linear_speed_m_s
                                  and api["object_angular"] < cfg.stable_object_angular_speed_rad_s)
        endpoint_stable = (endpoint_object_stable
                           and api["palm_linear"] < cfg.stable_palm_linear_speed_m_s
                           and api["palm_angular"] < cfg.stable_palm_angular_speed_rad_s
                           and api["relative_linear"] < cfg.stable_object_linear_speed_m_s
                           and api["relative_angular"] < cfg.stable_object_angular_speed_rad_s)
        table_supported = (forces[cfg.table_path] > cfg.min_table_contact_n
                           and abs(self.clearance) <= cfg.initial_table_height_tolerance_m)
        self.table_supported = table_supported
        conditions = [("initial_table_support_not_yet_verified", self.initial_support_step is None),
                      ("insufficient_bottom_clearance", self.clearance+1e-10 < cfg.lift_clearance_m),
                      ("fewer_than_two_finger_groups", len(self.contact_groups) < 2),
                      ("table_contact", forces[cfg.table_path] > cfg.max_external_contact_n),
                      ("mount_contact", mount_force > cfg.max_external_contact_n),
                      ("object_too_far_from_palm", self.palm_distance >= cfg.max_palm_distance_m),
                      ("api_speeds_not_settled", not endpoint_stable)]
        eligible = not any(failed for _, failed in conditions)
        previous = self.previous
        self.previous = dict(obj=obj, palm=palm, relative_position=relative_position, relative_q=relative_q,
                             table_supported=table_supported, object_stable=endpoint_object_stable,
                             endpoint_stable=endpoint_stable, eligible=eligible)
        self.reasons = [reason for reason, failed in conditions if failed]
        self.speeds = dict(api=api, derived=None)
        self.settled = self.qualifying = False
        if previous is None:
            self.reasons.append("need_previous_tick_for_interval")
            return self.summary()
        derived = dict(object_linear=math.dist(obj[:3], previous["obj"][:3])/cfg.dt,
                       object_angular=_angle(previous["obj"][3:7], obj[3:7])/cfg.dt,
                       palm_linear=math.dist(palm[:3], previous["palm"][:3])/cfg.dt,
                       palm_angular=_angle(previous["palm"][3:7], palm[3:7])/cfg.dt,
                       relative_linear=math.dist(relative_position, previous["relative_position"])/cfg.dt,
                       relative_angular=_angle(previous["relative_q"], relative_q)/cfg.dt)
        if not all(math.isfinite(v) for v in derived.values()):
            self._fail("nonfinite_pose_difference", integrity=True)
            return self.summary()
        self.speeds["derived"] = derived
        derived_object_stable = (derived["object_linear"] < cfg.stable_object_linear_speed_m_s
                                 and derived["object_angular"] < cfg.stable_object_angular_speed_rad_s)
        self.settled = (endpoint_stable and previous["endpoint_stable"] and derived_object_stable
                        and derived["palm_linear"] < cfg.stable_palm_linear_speed_m_s
                        and derived["palm_angular"] < cfg.stable_palm_angular_speed_rad_s
                        and derived["relative_linear"] < cfg.stable_object_linear_speed_m_s
                        and derived["relative_angular"] < cfg.stable_object_angular_speed_rad_s)
        if self.initial_support_step is None:
            initial_ok = (table_supported and previous["table_supported"] and endpoint_object_stable
                          and previous["object_stable"] and derived_object_stable)
            self.initial_ticks = self.initial_ticks+1 if initial_ok else 0
            self.best_initial_ticks = max(self.best_initial_ticks, self.initial_ticks)
            if self.initial_ticks*cfg.dt+1e-12 >= cfg.initial_support_s:
                self.initial_support_step = step
                self.phase = "GRASP_AND_LIFT"
                self.reasons = [r for r in self.reasons if r != "initial_table_support_not_yet_verified"]
            return self.summary()
        self.qualifying = eligible and previous["eligible"] and self.settled
        if not self.settled and "api_speeds_not_settled" not in self.reasons:
            self.reasons.append("pose_interval_or_previous_endpoint_not_settled")
        if eligible and not previous["eligible"]:
            self.reasons.append("need_two_qualifying_endpoints")
        self.final_ticks = self.final_ticks+1 if self.qualifying else 0
        self.best_final_ticks = max(self.best_final_ticks, self.final_ticks)
        self.phase = "FINAL_HOLD" if self.final_ticks else "GRASP_AND_LIFT"
        if self.final_ticks*cfg.dt+1e-12 >= cfg.final_hold_s:
            self.phase = "PASS"
            if self.passed_step is None:
                self.passed_step = step
        return self.summary()

    def summary(self):
        cfg = self.config
        task = ("NOT_VERIFIED" if self.integrity_failed or not self.records else
                "FAIL" if self.failures else "PASS" if self.phase == "PASS" else "NOT_ACHIEVED")
        return dict(schema="direct_tabletop_grasp_v1", task_result=task, phase=self.phase,
            trace_integrity="FAIL" if self.integrity_failed else "PASS" if self.records else "NOT_VERIFIED",
            config=asdict(cfg), records=self.records, valid_records=self.valid_records,
            last_physics_step=self.last_step, initial_support_physics_step=self.initial_support_step,
            passed_physics_step=self.passed_step,
            initial_hold_s=self.initial_ticks*cfg.dt, best_initial_hold_s=self.best_initial_ticks*cfg.dt,
            final_hold_s=self.final_ticks*cfg.dt, best_final_hold_s=self.best_final_ticks*cfg.dt,
            initial_table_support_result="PASS" if self.initial_support_step is not None else "NOT_ACHIEVED",
            object_min_z_world=self.minimum_z, bottom_clearance_m=self.clearance,
            palm_distance_m=self.palm_distance, finger_group_contact_n=dict(self.finger_forces),
            qualifying_finger_groups=list(self.contact_groups), external_contact_n=dict(self.external_forces),
            table_supported=self.table_supported, settled=self.settled, qualifying=self.qualifying,
            speeds=self.speeds, reasons=list(self.reasons), failures=[dict(v) for v in self.failures],
            warnings=["Physical trace only: object attachment and runtime pose-write absence require worker/source audit."])


def audit_grasp_trace(rows, config=None):
    """Replay measured rows and declared geometry; ignore all stored online flags."""
    tracker = GraspMetricTracker(config)
    for row in rows:
        tracker.update(row)
    return tracker.summary()
