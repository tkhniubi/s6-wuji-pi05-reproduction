"""Spawn and validate the first-stage primitive workcell.

This module must be imported only after Kit has been started with AppLauncher.
It intentionally contains no controller, network, device, or middleware client.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import carb
import omni.kit.app
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg

from ..workcell_config import PrimitiveSpec, REQUIRED_PRIM_PATHS, WorkcellConfig


CONTROL_BRIDGE_EXTENSIONS = ("isaacsim.ros2.bridge", "omni.isaac.ros2_bridge")

# The composite preview reuses the measured/placeholder-independent parts of
# the phase-one workcell, but must never respawn the toy robot/tool envelopes.
COMPOSITE_EXCLUDED_STATIC_PREFIXES = (
    "/World/Workcell/TianjiPlaceholder",
    "/World/Workcell/RightToolPlaceholder",
    "/World/Workcell/GlobalCameraPlaceholder",
)


@dataclass
class SpawnedWorkcell:
    """Handles returned after spawning a placeholder workcell."""

    config: WorkcellConfig
    dynamic_objects: dict[str, RigidObject]

    def write_data_to_sim(self) -> None:
        for rigid_object in self.dynamic_objects.values():
            rigid_object.write_data_to_sim()

    def update(self, dt: float) -> None:
        for rigid_object in self.dynamic_objects.values():
            rigid_object.update(dt)


def assert_control_bridges_disabled() -> None:
    """Fail closed if a ROS bridge was enabled by persistent Kit settings."""

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    enabled = [name for name in CONTROL_BRIDGE_EXTENSIONS if extension_manager.is_extension_enabled(name)]
    startup_bridge = carb.settings.get_settings().get("/isaac/startup/ros_bridge_extension")
    if enabled or startup_bridge not in (None, ""):
        raise RuntimeError(
            "control middleware bridge must remain disabled for placeholder smoke tests; "
            f"enabled={enabled}, startup_setting={startup_bridge!r}"
        )


def _ensure_parent_xforms(prim_path: str) -> None:
    stage = sim_utils.get_current_stage()
    components = prim_path.strip("/").split("/")[:-1]
    current = ""
    for component in components:
        current += f"/{component}"
        if current == "/World":
            continue
        if not stage.GetPrimAtPath(current).IsValid():
            sim_utils.create_prim(current, "Xform")


def _shape_cfg(spec: PrimitiveSpec, *, dynamic: bool):
    common: dict = {
        "collision_props": sim_utils.CollisionPropertiesCfg(),
        "visual_material": sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color, roughness=0.65),
    }
    if dynamic:
        common["rigid_props"] = sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            linear_damping=0.02,
            angular_damping=0.02,
            max_depenetration_velocity=1.0,
        )
        common["mass_props"] = sim_utils.MassPropertiesCfg(mass=spec.mass)

    if spec.shape == "cuboid":
        if spec.size is None:
            raise RuntimeError(f"validated cuboid has no size: {spec.path}")
        return sim_utils.CuboidCfg(size=spec.size, **common)
    if spec.shape == "cylinder":
        if spec.radius is None or spec.height is None:
            raise RuntimeError(f"validated cylinder has incomplete dimensions: {spec.path}")
        return sim_utils.CylinderCfg(radius=spec.radius, height=spec.height, **common)
    if spec.shape == "capsule":
        if spec.radius is None or spec.height is None:
            raise RuntimeError(f"validated capsule has incomplete dimensions: {spec.path}")
        return sim_utils.CapsuleCfg(radius=spec.radius, height=spec.height, **common)
    raise RuntimeError(f"unsupported validated shape: {spec.shape}")


def spawn_placeholder_workcell(config: WorkcellConfig) -> SpawnedWorkcell:
    """Spawn local primitive assets and return handles for dynamic objects."""

    if not sim_utils.get_current_stage().GetPrimAtPath("/World/Workcell").IsValid():
        sim_utils.create_prim("/World/Workcell", "Xform")

    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.82, 0.86))
    light_cfg.func("/World/WorkcellLight", light_cfg)

    for spec in config.static_primitives:
        _ensure_parent_xforms(spec.path)
        shape_cfg = _shape_cfg(spec, dynamic=False)
        shape_cfg.func(
            spec.path,
            shape_cfg,
            translation=spec.translation,
            orientation=spec.orientation,
        )

    dynamic_objects: dict[str, RigidObject] = {}
    for spec in config.dynamic_objects:
        if spec.name is None:
            raise RuntimeError(f"validated dynamic object has no name: {spec.path}")
        _ensure_parent_xforms(spec.path)
        object_cfg = RigidObjectCfg(
            prim_path=spec.path,
            spawn=_shape_cfg(spec, dynamic=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.translation, rot=spec.orientation),
        )
        dynamic_objects[spec.name] = RigidObject(cfg=object_cfg)

    return SpawnedWorkcell(config=config, dynamic_objects=dynamic_objects)


def spawn_environment_and_task(config: WorkcellConfig) -> SpawnedWorkcell:
    """Spawn only the floor, table, task props, and dynamic task objects.

    The phase-one configuration also contains deliberately crude Tianji,
    end-effector, and global-camera primitives.  A scene which references the
    upstream Tianji/Wuji/D405 assets must exclude those paths rather than hide
    them after creation, so a user cannot mistake a toy envelope for a real
    asset.
    """

    if not sim_utils.get_current_stage().GetPrimAtPath("/World/Workcell").IsValid():
        sim_utils.create_prim("/World/Workcell", "Xform")

    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.82, 0.86))
    light_cfg.func("/World/WorkcellLight", light_cfg)

    selected_static = tuple(
        spec
        for spec in config.static_primitives
        if not spec.path.startswith(COMPOSITE_EXCLUDED_STATIC_PREFIXES)
    )
    if not selected_static:
        raise RuntimeError("composite workcell selection unexpectedly contains no static primitives")

    for spec in selected_static:
        _ensure_parent_xforms(spec.path)
        shape_cfg = _shape_cfg(spec, dynamic=False)
        shape_cfg.func(
            spec.path,
            shape_cfg,
            translation=spec.translation,
            orientation=spec.orientation,
        )

    dynamic_objects: dict[str, RigidObject] = {}
    for spec in config.dynamic_objects:
        if spec.path.startswith(COMPOSITE_EXCLUDED_STATIC_PREFIXES):
            raise RuntimeError(f"dynamic object is below an excluded composite prefix: {spec.path}")
        if spec.name is None:
            raise RuntimeError(f"validated dynamic object has no name: {spec.path}")
        _ensure_parent_xforms(spec.path)
        object_cfg = RigidObjectCfg(
            prim_path=spec.path,
            spawn=_shape_cfg(spec, dynamic=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.translation, rot=spec.orientation),
        )
        dynamic_objects[spec.name] = RigidObject(cfg=object_cfg)

    return SpawnedWorkcell(config=config, dynamic_objects=dynamic_objects)


def validate_environment_and_task_prims(config: WorkcellConfig) -> tuple[str, ...]:
    """Validate the composite subset and prove toy placeholders are absent."""

    stage = sim_utils.get_current_stage()
    expected = tuple(
        spec.path
        for spec in (*config.static_primitives, *config.dynamic_objects)
        if not spec.path.startswith(COMPOSITE_EXCLUDED_STATIC_PREFIXES)
    )
    missing = [path for path in expected if not stage.GetPrimAtPath(path).IsValid()]
    if missing:
        raise RuntimeError(f"composite environment is missing configured prims: {missing}")

    forbidden = [
        str(prim.GetPath())
        for prefix in COMPOSITE_EXCLUDED_STATIC_PREFIXES
        for prim in [stage.GetPrimAtPath(prefix)]
        if prim.IsValid()
    ]
    if forbidden:
        raise RuntimeError(f"toy placeholder roots leaked into composite scene: {forbidden}")
    return expected


def validate_required_prims(config: WorkcellConfig) -> None:
    """Confirm that every configured and semantically required prim exists."""

    stage = sim_utils.get_current_stage()
    expected = set(config.all_prim_paths) | set(REQUIRED_PRIM_PATHS)
    missing = sorted(path for path in expected if not stage.GetPrimAtPath(path).IsValid())
    if missing:
        raise RuntimeError(f"placeholder stage is missing prims: {missing}")


def validate_dynamic_states(workcell: SpawnedWorkcell) -> dict[str, tuple[float, float, float]]:
    """Return final positions after checking finite state and table support.

    The table check is intentionally specific to this phase-one primitive
    workcell. It proves that each complete primitive footprint is inside the
    table top and that its lowest point is resting on the top surface. It does
    not claim contact-model or material fidelity.
    """

    table = workcell.config.primitive_by_path("/World/Workcell/Table/Top")
    if table.shape != "cuboid" or table.size is None:
        raise RuntimeError("validated table top must remain a cuboid")
    table_min_x = table.translation[0] - 0.5 * table.size[0]
    table_max_x = table.translation[0] + 0.5 * table.size[0]
    table_min_y = table.translation[1] - 0.5 * table.size[1]
    table_max_y = table.translation[1] + 0.5 * table.size[1]
    table_top_z = table.translation[2] + 0.5 * table.size[2]

    def world_half_extents(spec: PrimitiveSpec, quat_wxyz: tuple[float, float, float, float]):
        w, x, y, z = quat_wxyz
        rotation = (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        )
        if spec.shape == "cuboid" and spec.size is not None:
            local = tuple(0.5 * value for value in spec.size)
            return tuple(sum(abs(row[index]) * local[index] for index in range(3)) for row in rotation)
        if spec.shape in {"cylinder", "capsule"} and spec.radius is not None and spec.height is not None:
            result = []
            for row in rotation:
                axial_component = min(1.0, abs(row[2]))
                if spec.shape == "capsule":
                    extent = axial_component * 0.5 * spec.height + spec.radius
                else:
                    radial_component = math.sqrt(max(0.0, 1.0 - axial_component * axial_component))
                    extent = axial_component * 0.5 * spec.height + radial_component * spec.radius
                result.append(extent)
            return tuple(result)
        raise RuntimeError(f"cannot compute support extent for {spec.path}")

    positions: dict[str, tuple[float, float, float]] = {}
    for name, rigid_object in workcell.dynamic_objects.items():
        root_pos = rigid_object.data.root_pos_w
        root_quat = rigid_object.data.root_quat_w
        if root_pos.shape != (1, 3):
            raise RuntimeError(f"{name} expected one 3D state, received shape {tuple(root_pos.shape)}")
        if root_quat.shape != (1, 4):
            raise RuntimeError(f"{name} expected one quaternion, received shape {tuple(root_quat.shape)}")
        if not bool(torch.isfinite(root_pos).all().item()) or not bool(torch.isfinite(root_quat).all().item()):
            raise RuntimeError(f"{name} contains a non-finite pose")
        if bool((torch.abs(root_pos) > 10.0).any().item()):
            raise RuntimeError(f"{name} escaped the placeholder workcell: {root_pos}")
        if float(root_pos[0, 2].item()) < -0.01:
            raise RuntimeError(f"{name} penetrated the floor: {root_pos}")
        position = tuple(float(value) for value in root_pos[0].tolist())
        quaternion = tuple(float(value) for value in root_quat[0].tolist())
        spec = workcell.config.primitive_by_path(rigid_object.cfg.prim_path)
        half_x, half_y, half_z = world_half_extents(spec, quaternion)
        support_tolerance = 2.5e-3
        if position[0] - half_x < table_min_x or position[0] + half_x > table_max_x:
            raise RuntimeError(f"{name} is not fully inside the table x bounds")
        if position[1] - half_y < table_min_y or position[1] + half_y > table_max_y:
            raise RuntimeError(f"{name} is not fully inside the table y bounds")
        if not math.isclose(position[2] - half_z, table_top_z, rel_tol=0.0, abs_tol=support_tolerance):
            raise RuntimeError(
                f"{name} is not supported on the table top: bottom={position[2] - half_z:.6f}, "
                f"table_top={table_top_z:.6f}"
            )
        positions[name] = position
    return positions
