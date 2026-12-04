"""Pure-Python, simulation-only dynamic workcell planning.

This does not promote the unchanged preview configuration into a calibrated
robot description. All newly introduced contact parameters are experimental.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from ..workcell_config import PrimitiveSpec


ROBOT_PATH = "/World/Workcell/Tianji"
HAND_PATH = f"{ROBOT_PATH}/Wuji2"
RIGHT_BODY_NAME = "Link7_R"
HAND_MOUNT_BODY_NAME = "r_mount"
EXPECTED_REVOLUTE_JOINTS = 34
CHOPSTICK_NAMES = {"ChopstickA": "chopstick_a", "ChopstickB": "chopstick_b"}
WORKCELL_PROFILES = ("baseline", "pickup-v1", "pickup-ready-v2")
# New ready-pose layout: rigid +90deg yaw of the COMPLETE fixture/stick pair,
# about the old pair centre, then translate left of the open right hand.
# World +Y forward, -X left, +Z up. Neither robot nor input axes are rotated.
READY_FIXTURE_CENTER_M = (-0.36, 0.73, 0.984)
READY_FIXTURE_YAW_RAD = math.pi / 2


@dataclass(frozen=True)
class ContactParameters:
    """Nominal test parameters, not measured real hardware properties."""

    chopstick_mass_kg: float = 0.006
    static_friction: float = 0.8
    dynamic_friction: float = 0.6
    contact_offset_m: float = 0.001
    rest_offset_m: float = 0.0
    arm_collision_bbox_scale: float = 1.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.chopstick_mass_kg <= 0.1:
            raise ValueError("chopstick mass must be in (0, 0.1] kg")
        if not 0 <= self.dynamic_friction <= self.static_friction <= 2.0:
            raise ValueError("require 0 <= dynamic friction <= static friction <= 2")
        if not 0 <= self.rest_offset_m < self.contact_offset_m <= 0.004:
            raise ValueError("require 0 <= rest offset < contact offset <= 4 mm")
        if not 0.8 <= self.arm_collision_bbox_scale <= 1.2:
            raise ValueError("experimental arm bbox scale must be within [0.8, 1.2]")


def dynamic_workcell_specs(config, parameters: ContactParameters, *, profile="baseline"):
    """Copy the preview subset and promote only the two task sticks to dynamics.

    Table legs are put inside the existing tabletop footprint. Earlier photo
    preview dimensions place two legs outside its depth; this new experiment
    fixes that locally, never mutating the source preview configuration.
    """

    if profile not in WORKCELL_PROFILES:
        raise ValueError(f"unknown workcell profile: {profile!r}")
    static, dynamic = [], list(config.dynamic_objects)
    table = next(item for item in config.static_primitives if item.path.endswith("/Table/Top"))
    if table.size is None:
        raise ValueError("table top requires cuboid dimensions")
    for spec in config.static_primitives:
        leaf = spec.path.rsplit("/", 1)[-1]
        if leaf in CHOPSTICK_NAMES:
            dynamic.append(replace(spec, name=CHOPSTICK_NAMES[leaf], mass=parameters.chopstick_mass_kg))
        elif "/Table/Leg" in spec.path:
            x_sign = -1 if "Left" in leaf else 1
            y_sign = 1 if "Front" in leaf else -1
            position = (
                table.translation[0] + x_sign * (table.size[0] / 2 - 0.07),
                table.translation[1] + y_sign * (table.size[1] / 2 - 0.07),
                spec.translation[2],
            )
            static.append(replace(spec, translation=position))
        else:
            static.append(spec)
    names = [item.name for item in dynamic]
    if len(names) != len(set(names)) or not set(CHOPSTICK_NAMES.values()).issubset(names):
        raise ValueError("require exactly one dynamic instance of each chopstick")
    if any(item.mass is None or item.mass <= 0 for item in dynamic):
        raise ValueError("all dynamic task objects require positive explicit masses")
    if profile != "baseline":
        static, dynamic = _pickup_workcell_specs(config, parameters, static, dynamic)
        if profile == "pickup-ready-v2":
            old_center = _pickup_layout(config, parameters)["stick_pair_center_m"]
            def moved(spec):
                return replace(spec, translation=_ready_fixture_point(spec.translation, old_center),
                               orientation=_ready_fixture_orientation(spec.orientation))
            static = tuple(moved(spec) if "/PickupFixture/" in spec.path else spec for spec in static)
            dynamic = tuple(moved(spec) if spec.name in CHOPSTICK_NAMES.values() else spec for spec in dynamic)
        return static, dynamic
    return tuple(static), tuple(dynamic)


def _ready_fixture_point(point, old_center):
    x, y, z = (value-origin for value, origin in zip(point, old_center))
    c, s = math.cos(READY_FIXTURE_YAW_RAD), math.sin(READY_FIXTURE_YAW_RAD)
    return (READY_FIXTURE_CENTER_M[0]+c*x-s*y,
            READY_FIXTURE_CENTER_M[1]+s*x+c*y, READY_FIXTURE_CENTER_M[2]+z)


def _ready_fixture_orientation(quaternion_wxyz):
    # Left multiplication by WORLD yaw. Preserve the 35deg slope, not roll it.
    w, x, y, z = quaternion_wxyz
    c, s = math.cos(READY_FIXTURE_YAW_RAD/2), math.sin(READY_FIXTURE_YAW_RAD/2)
    return (c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w)


def _pickup_layout(config, parameters):
    """One local geometry source shared by pure tests, metadata, and Kit authoring."""

    sticks = [spec for spec in config.static_primitives
              if spec.path.rsplit("/", 1)[-1] in CHOPSTICK_NAMES]
    if len(sticks) != 2 or any(spec.shape != "cylinder" for spec in sticks):
        raise ValueError("pickup-v1 requires two cylindrical chopsticks")
    if any(not math.isclose(spec.radius, 0.004) or not math.isclose(spec.height, 0.24)
           for spec in sticks):
        raise ValueError("pickup-v1 fixture is sized for the provisional 8 mm by 240 mm sticks")
    angle = math.radians(35.0)
    # The floor's +Y points downhill, away from the robot; +Z is its upper normal.
    # The sticks' local +Z points uphill, toward the robot, not into a blind hole.
    contact_clearance = 2.0 * parameters.contact_offset_m + 0.001
    radius, wall_thickness, floor_thickness = 0.004, 0.003, 0.005
    inner_half_width = radius + contact_clearance
    pitch = max(0.022, 2 * (inner_half_width + wall_thickness) + 0.002)
    floor_start = -0.030
    floor_end = 0.120 + contact_clearance + 0.004
    center = (0.20, 0.46, 0.984)
    grasp_t = -0.060 / math.cos(angle)
    return {
        "tabletop_z_m": 0.88,
        "table_center_m": (-0.35, 0.65, 0.86),
        "table_size_m": (1.40, 0.80, 0.04),
        "stick_pair_center_m": center,
        "inclination_rad": angle,
        "inclination_deg": 35.0,
        "stick_radius_m": radius,
        "stick_length_m": 0.24,
        "stick_center_pitch_m": pitch,
        "contact_clearance_m": contact_clearance,
        "inner_half_width_m": inner_half_width,
        "wall_thickness_m": wall_thickness,
        "floor_thickness_m": floor_thickness,
        "wall_height_m": 0.014,
        "floor_range_downhill_m": (floor_start, floor_end),
        "floor_normal_center_m": -radius - contact_clearance - floor_thickness / 2,
        "channel_quaternion_wxyz": (math.cos(angle / 2), -math.sin(angle / 2), 0., 0.),
        "stick_quaternion_wxyz": (math.cos((math.pi / 2 - angle) / 2),
                                     math.sin((math.pi / 2 - angle) / 2), 0., 0.),
        "exposed_length_m": 0.120 + floor_start,
        "grasp_center_m": (center[0], center[1] + grasp_t * math.cos(angle),
                             center[2] - grasp_t * math.sin(angle)),
    }


def _channel_world(layout, x, downhill, normal):
    center = layout["stick_pair_center_m"]
    angle = layout["inclination_rad"]
    return (center[0] + x,
            center[1] + downhill * math.cos(angle) + normal * math.sin(angle),
            center[2] - downhill * math.sin(angle) + normal * math.cos(angle))


def workcell_profile_metadata(config, parameters: ContactParameters, *, profile="baseline"):
    """Uncalibrated layout facts; no claim that a task or real reach was validated."""

    if profile not in WORKCELL_PROFILES:
        raise ValueError(f"unknown workcell profile: {profile!r}")
    table = next(item for item in config.static_primitives if item.path.endswith("/Table/Top"))
    if profile == "baseline":
        return {"name": profile, "status": "UNCHANGED_BASELINE_PREVIEW_GEOMETRY",
                "tabletop_z_m": table.translation[2] + table.size[2] / 2,
                "fixture": None, "calibrated_to_real_workcell": False}
    layout = _pickup_layout(config, parameters)
    if profile == "pickup-ready-v2":
        old_center = layout["stick_pair_center_m"]
        layout["grasp_center_m"] = _ready_fixture_point(layout["grasp_center_m"], old_center)
        layout["stick_pair_center_m"] = READY_FIXTURE_CENTER_M
        for key in ("channel_quaternion_wxyz", "stick_quaternion_wxyz"):
            layout[key] = _ready_fixture_orientation(layout[key])
        layout["yaw_from_pickup_v1_deg"] = 90.0
        layout["placement_basis"] = "LEFT_OF_HUMAN_READY_RIGHT_HAND_WORLD_MINUS_X_CCW_FROM_ABOVE"
    # Geometry uses tuples, but EpisodeWriter deliberately accepts native JSON
    # types only (json.dumps would silently accept tuples and conceal the bug).
    # Convert our own flat layout vectors at the metadata producer boundary;
    # never relax the recorder's strict finite JSON contract.
    json_layout = {key: list(value) if isinstance(value, tuple) else value
                   for key, value in layout.items()}
    return {
        "name": profile, "status": "PROVISIONAL_SIM_ONLY_PICKUP_LAYOUT_NOT_REAL_MEASUREMENTS",
        "calibrated_to_real_workcell": False,
        "tabletop_z_m": layout["tabletop_z_m"],
        "table_center_m": list(layout["table_center_m"]), "table_size_m": list(layout["table_size_m"]),
        "task_center_m": list(layout["grasp_center_m"]),
        "local_view_eye_m": [0.65, 0.12, 1.38],
        "local_view_target_m": list(layout["grasp_center_m"]),
        "local_view_status": "AUXILIARY_OBSERVER_NOT_D405_SENSOR_OR_CALIBRATION",
        "fixture": {
            **json_layout,
            "design": "TWO_OPEN_TOP_INCLINED_U_CHANNELS_WITH_LOWER_END_STOPS",
            "collision": "SEPARATE_BOXES_NO_CONVEX_HULL_BRIDGING_THE_OPEN_CHANNELS",
            "retention": "GRAVITY_FRICTION_AND_CONTACT_ONLY_NO_FIXED_JOINTS",
            "manufacturing_status": "CONCEPT_ONLY_NOT_A_MACHINING_DRAWING",
            "grasp_acceptance": "NOT_VERIFIED",
        },
    }


def _pickup_workcell_specs(config, parameters, static, dynamic):
    layout = _pickup_layout(config, parameters)
    table_center, table_size = layout["table_center_m"], layout["table_size_m"]
    tabletop = layout["tabletop_z_m"]
    moved_static = []
    for spec in static:
        leaf = spec.path.rsplit("/", 1)[-1]
        if spec.path.endswith("/Table/Top"):
            spec = replace(spec, size=table_size, translation=table_center)
        elif "/Table/Leg" in spec.path:
            height = tabletop - table_size[2]
            x_sign = -1 if "Left" in leaf else 1
            y_sign = 1 if "Front" in leaf else -1
            spec = replace(spec, size=(*spec.size[:2], height), translation=(
                table_center[0] + x_sign * (table_size[0] / 2 - 0.07),
                table_center[1] + y_sign * (table_size[1] / 2 - 0.07), height / 2))
        moved_static.append(spec)

    moved_dynamic = []
    clearance = layout["contact_clearance_m"]
    for spec in dynamic:
        if spec.name in CHOPSTICK_NAMES.values():
            sign = -1 if spec.name == "chopstick_a" else 1
            spec = replace(spec, translation=_channel_world(
                layout, sign * layout["stick_center_pitch_m"] / 2, 0., 0.),
                orientation=layout["stick_quaternion_wxyz"])
        elif spec.name == "cube":
            spec = replace(spec, translation=(-0.04, 0.62, tabletop + spec.size[2] / 2 + clearance))
        elif spec.name == "capsule":
            # UsdGeomCapsule height describes the cylinder between hemispheres.
            spec = replace(spec, translation=(-0.18, 0.73,
                tabletop + spec.height / 2 + spec.radius + clearance))
        else:
            raise ValueError(f"pickup-v1 has no explicit placement for task object {spec.name!r}")
        moved_dynamic.append(spec)

    root = "/World/Workcell/PickupFixture"
    color, rail_color = (0.18, 0.28, 0.35), (0.32, 0.46, 0.54)
    quat = layout["channel_quaternion_wxyz"]

    def box(name, size, position, orientation=(1., 0., 0., 0.), material_color=color):
        moved_static.append(PrimitiveSpec(path=f"{root}/{name}", shape="cuboid",
            translation=position, orientation=orientation, color=material_color, size=size))

    # The rack is a static assembly. Boxes may meet/overlap each other, but none
    # overlaps a dynamic object at startup. No rigid-body or fixed-joint API is
    # authored on it, and no single convex hull can fill the two open slots.
    base_top = tabletop + 0.008
    box("Base", (0.09, 0.22, 0.008), (0.20, 0.49, tabletop + 0.004))
    floor_start, floor_end = layout["floor_range_downhill_m"]
    floor_length, floor_mid = floor_end - floor_start, (floor_start + floor_end) / 2
    inner, wall = layout["inner_half_width_m"], layout["wall_thickness_m"]
    floor_n, floor_thickness = layout["floor_normal_center_m"], layout["floor_thickness_m"]
    for index, sign in enumerate((-1, 1)):
        x = sign * layout["stick_center_pitch_m"] / 2
        channel = f"Channel{index + 1}"
        box(f"{channel}/Floor", (2 * (inner + wall), floor_length, floor_thickness),
            _channel_world(layout, x, floor_mid, floor_n), quat, rail_color)
        wall_n = floor_n + floor_thickness / 2 + layout["wall_height_m"] / 2
        for side, side_sign in (("Left", -1), ("Right", 1)):
            box(f"{channel}/{side}Wall", (wall, floor_length, layout["wall_height_m"]),
                _channel_world(layout, x + side_sign * (inner + wall / 2), floor_mid, wall_n),
                quat, rail_color)
        stop_thickness, stop_height = 0.004, 0.018
        box(f"{channel}/LowerEndStop", (2 * (inner + wall), stop_thickness, stop_height),
            _channel_world(layout, x, 0.120 + clearance + stop_thickness / 2,
                floor_n + floor_thickness / 2 + stop_height / 2), quat, rail_color)
    for index, downhill in enumerate((0.0, 0.095)):
        underside = _channel_world(layout, 0., downhill, floor_n - floor_thickness / 2)
        # Static support posts touch the undersides; small static overlap at the
        # sloped interface is intentional, not penetration of a dynamic stick.
        height = underside[2] - base_top
        box(f"Pedestal{index + 1}", (0.075, 0.016, height),
            (underside[0], underside[1], base_top + height / 2))
    return tuple(moved_static), tuple(moved_dynamic)


def topology_errors(*, articulation_roots, revolute_joints, world_fixed_joints,
                    nested_bodies, wrist_joint_present, hand_colliders, arm_colliders):
    """Serializable acceptance rules reusable by the USD check and unit tests."""

    errors = []
    if articulation_roots != 1:
        errors.append("expected exactly one articulation root")
    if revolute_joints != EXPECTED_REVOLUTE_JOINTS:
        errors.append("expected 14 Tianji + 20 Wuji revolute joints")
    if world_fixed_joints != 1:
        errors.append("expected one world anchor; the hand must not remain independently fixed")
    if nested_bodies:
        errors.append("rigid bodies must not be nested under another rigid body")
    if not wrist_joint_present:
        errors.append("missing physical wrist fixed joint")
    if hand_colliders < 20:
        errors.append("hand lacks segment-level external contact geometry")
    if arm_colliders < 0:
        errors.append("invalid arm collider count")
    return errors
