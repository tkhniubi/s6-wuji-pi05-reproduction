"""Dynamic Tianji/Wuji2 Beta2 experiment, separate from the static preview.

Import ONLY after Isaac Lab AppLauncher starts Kit. No ROS, sockets, device SDK
or real-robot command path exists here. Geometry poses are still provisional.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg

from ..composite_config import load_composite_config
from ..sim.placeholder_workcell import assert_control_bridges_disabled
from .asset_plan import (ContactParameters, HAND_MOUNT_BODY_NAME, HAND_PATH,
                         RIGHT_BODY_NAME, ROBOT_PATH, dynamic_workcell_specs,
                         topology_errors, workcell_profile_metadata)


RIGHT_TIP_PATH = f"{ROBOT_PATH}/{RIGHT_BODY_NAME}/ee_link_R"
VISUAL_ASSEMBLY_PATH = f"{RIGHT_TIP_PATH}/TeleopToolVisuals"
D405_PATH = f"{VISUAL_ASSEMBLY_PATH}/D405Visual"
D405_CAMERA_PATH = f"{D405_PATH}/Camera"
CENTRAL_CAMERA_PATH = "/World/Workcell/CameraSensors/CentralCamera/Camera"
WRIST_JOINT_PATH = f"{ROBOT_PATH}/joints/teleop_wuji_wrist_fixed"


@dataclass
class TeleopScene:
    robot: Articulation
    objects: dict[str, RigidObject]
    metadata: dict

    @property
    def camera_path(self):
        return D405_CAMERA_PATH

    def write_data_to_sim(self):
        self.robot.write_data_to_sim()
        for obj in self.objects.values():
            obj.write_data_to_sim()

    def update(self, dt):
        self.robot.update(dt)
        for obj in self.objects.values():
            obj.update(dt)


def _pose(prim, position, orientation):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*position))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(orientation[0], Gf.Vec3d(*orientation[1:])))


def _matrix_pose(prim, matrix):
    transform = Gf.Transform(matrix)
    quat = transform.GetRotation().GetQuat()
    _pose(prim, tuple(transform.GetTranslation()), (quat.GetReal(), *quat.GetImaginary()))


def _reference(stage, path, asset, source_prim):
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    if not root.GetReferences().AddReference(Sdf.Reference(str(asset), Sdf.Path(source_prim))):
        raise RuntimeError(f"cannot reference {asset}")
    return root


def _world(stage, path):
    return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _bind_contact(prim, material, parameters):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collision.CreateContactOffsetAttr(parameters.contact_offset_m)
    collision.CreateRestOffsetAttr(parameters.rest_offset_m)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _author_colliders(stage, material, parameters, arm_collision):
    """Hand: visual mesh convex hulls. Arm: per-body local AABB boxes.

    These are conservative/approximate contact shapes, not manufacturer collision
    models. No raw triangle collision on moving articulation links is enabled.
    """

    hand_count = 0
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(HAND_PATH))):
        if prim.IsA(UsdGeom.Mesh):
            _bind_contact(prim, material, parameters)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            prim.SetCustomDataByKey("teleopCollisionSource", "APPROXIMATE_VISUAL_MESH_CONVEX_HULL")
            hand_count += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            # The five official tip marker bodies have zero mass and no mesh.
            # Avoid implicit PhysX unit-mass fallback while retaining their TFs.
            mass = UsdPhysics.MassAPI(prim)
            if mass.GetMassAttr().Get() == 0:
                mass.CreateMassAttr(1.0e-6)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0e-10))
                prim.SetCustomDataByKey("teleopDummyMarkerMassKg", 1.0e-6)
    arm_count = 0
    if arm_collision:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        for body in list(Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH))):
            if str(body.GetPath()).startswith(HAND_PATH) or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            bounds = cache.ComputeUntransformedBound(body).ComputeAlignedRange()
            if bounds.IsEmpty():
                continue
            size = bounds.GetSize() * parameters.arm_collision_bbox_scale
            if min(size) <= 0:
                continue
            collider = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("TeleopCollisionApprox"))
            collider.CreateSizeAttr(1.0)
            _pose(collider.GetPrim(), tuple(bounds.GetMidpoint()), (1.0, 0.0, 0.0, 0.0))
            collider.AddScaleOp().Set(size)
            collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            _bind_contact(collider.GetPrim(), material, parameters)
            collider.GetPrim().SetCustomDataByKey("teleopCollisionSource", "APPROXIMATE_BODY_LOCAL_AABB")
            arm_count += 1
    return hand_count, arm_count


def _attach_hand(stage, config):
    # The reference is a SIBLING of Link7_R, never nested under a rigid body.
    hand = _reference(stage, HAND_PATH, config.assets.wuji_usd, config.assets.wuji_default_prim)
    transform = config.transforms["ee_to_r_mount"]
    _pose(hand, transform.translation_m, transform.quaternion_wxyz)
    relative = UsdGeom.Xformable(hand).GetLocalTransformation()
    hand_in_robot = relative * _world(stage, RIGHT_TIP_PATH) * _world(stage, ROBOT_PATH).GetInverse()
    _matrix_pose(hand, hand_in_robot)
    removed_roots, removed_world_joints = 0, 0
    for prim in list(Usd.PrimRange(hand)):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            removed_roots += 1
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.Joint(prim)
            if not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets():
                prim.SetActive(False)
                removed_world_joints += 1
    if (removed_roots, removed_world_joints) != (1, 1):
        raise RuntimeError(f"unexpected Wuji anchor topology: {(removed_roots, removed_world_joints)}")

    body0 = f"{ROBOT_PATH}/{RIGHT_BODY_NAME}"
    body1 = f"{HAND_PATH}/{HAND_MOUNT_BODY_NAME}"
    joint = UsdPhysics.FixedJoint.Define(stage, WRIST_JOINT_PATH)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    frame = Gf.Transform(_world(stage, body1) * _world(stage, body0).GetInverse())
    quat = frame.GetRotation().GetQuat()
    joint.CreateLocalPos0Attr(Gf.Vec3f(*frame.GetTranslation()))
    joint.CreateLocalRot0Attr(Gf.Quatf(quat.GetReal(), Gf.Vec3f(*quat.GetImaginary())))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateExcludeFromArticulationAttr(False)
    joint.GetPrim().SetCustomDataByKey("mountStatus", "PROVISIONAL_UNCALIBRATED_RIGID_WELD")


def _tool_visuals(stage, config):
    UsdGeom.Xform.Define(stage, VISUAL_ASSEMBLY_PATH)
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.32, 0.35))
    adapter = config.adapter_proxy
    shape = sim_utils.CylinderCfg(radius=adapter.radius_m, height=adapter.axial_length_m, visual_material=material)
    shape.func(f"{VISUAL_ASSEMBLY_PATH}/AdapterConcept", shape, translation=adapter.center_in_ee_m,
               orientation=(math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0))
    for segment in config.camera_bracket_proxy.segments:
        shape = sim_utils.CuboidCfg(size=segment.size_m, visual_material=material)
        shape.func(f"{VISUAL_ASSEMBLY_PATH}/D405BracketConcept/{segment.name}", shape,
                   translation=segment.center_in_ee_m)
    camera = _reference(stage, D405_PATH, config.assets.d405_visual_usd, config.assets.d405_default_prim)
    mount = config.transforms["ee_to_d405_mount"]
    _pose(camera, mount.translation_m, mount.quaternion_wxyz)
    optical = config.transforms["d405_mount_to_optical"]
    q = optical.quaternion_wxyz
    usd_q = Gf.Quatd(q[0], Gf.Vec3d(*q[1:])) * Gf.Quatd(0, Gf.Vec3d(1, 0, 0))
    sensor = UsdGeom.Camera.Define(stage, D405_CAMERA_PATH)
    _pose(sensor.GetPrim(), optical.translation_m, (usd_q.GetReal(), *usd_q.GetImaginary()))
    sensor.CreateFocalLengthAttr(1.93)
    sensor.CreateHorizontalApertureAttr(3.855)
    sensor.CreateVerticalApertureAttr(3.855 * 480 / 848)
    sensor.CreateClippingRangeAttr(Gf.Vec2f(0.07, 3.0))
    camera.SetCustomDataByKey("calibrationStatus", "PROVISIONAL_V1_THUMB_PALM_OFFSET_NOT_CALIBRATED")


def _shape(spec, dynamic, parameters):
    common = dict(collision_props=sim_utils.CollisionPropertiesCfg(
        contact_offset=parameters.contact_offset_m, rest_offset=parameters.rest_offset_m),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color, roughness=0.65),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=parameters.static_friction,
            dynamic_friction=parameters.dynamic_friction, restitution=0.0))
    if dynamic:
        common.update(rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
            linear_damping=0.02, angular_damping=0.02, max_depenetration_velocity=0.5,
            solver_position_iteration_count=16, solver_velocity_iteration_count=4),
            mass_props=sim_utils.MassPropertiesCfg(mass=spec.mass))
    if spec.shape == "cuboid":
        return sim_utils.CuboidCfg(size=spec.size, **common)
    if spec.shape == "cylinder":
        return sim_utils.CylinderCfg(radius=spec.radius, height=spec.height, **common)
    if spec.shape == "capsule":
        return sim_utils.CapsuleCfg(radius=spec.radius, height=spec.height, **common)
    raise ValueError(f"unsupported primitive {spec.shape}")


def validate_teleop_topology(stage=None):
    """Fail before stepping if the hand is still an independently fixed robot."""

    stage = stage or sim_utils.get_current_stage()
    counts = dict(articulation_roots=0, revolute_joints=0, world_fixed_joints=0,
                  nested_bodies=0, wrist_joint_present=False, hand_colliders=0, arm_colliders=0)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH)):
        path = str(prim.GetPath())
        counts["articulation_roots"] += int(prim.HasAPI(UsdPhysics.ArticulationRootAPI))
        counts["revolute_joints"] += int(prim.IsA(UsdPhysics.RevoluteJoint))
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.Joint(prim)
            counts["world_fixed_joints"] += int(not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets())
            if path == WRIST_JOINT_PATH:
                counts["wrist_joint_present"] = True
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            ancestor = prim.GetParent()
            while ancestor and ancestor.GetPath() != Sdf.Path.absoluteRootPath:
                if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                    counts["nested_bodies"] += 1
                    break
                ancestor = ancestor.GetParent()
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            counts["hand_colliders" if path.startswith(HAND_PATH) else "arm_colliders"] += 1
    errors = topology_errors(**counts)
    if errors:
        raise RuntimeError(f"invalid teleop composition: {errors}; counts={counts}")
    return counts


def create_teleop_scene(config=None, *, arm_collision=True, contact_parameters=None, enable_ccd=False,
                        workcell_profile="baseline"):
    """Build once, before ``sim.reset()``, then use only articulation targets.

    Returns ``TeleopScene(robot, objects, metadata)``. The runner owns simulation
    reset/steps, target limiting, input gating, logging and dynamic acceptance.
    D405 is a USD camera prim; a renderer/sensor can be attached by the runner.
    """

    assert_control_bridges_disabled()
    config = config or load_composite_config()
    parameters = contact_parameters or ContactParameters()
    # Reject an unknown profile or incompatible fixture before authoring any USD.
    static, dynamic = dynamic_workcell_specs(config, parameters, profile=workcell_profile)
    profile_metadata = workcell_profile_metadata(config, parameters, profile=workcell_profile)
    stage = sim_utils.get_current_stage()
    if stage.GetPrimAtPath(ROBOT_PATH).IsValid():
        raise RuntimeError("teleop scene must be created in an empty new stage, not over an existing preview")
    UsdGeom.Xform.Define(stage, "/World/Workcell")
    root = _reference(stage, ROBOT_PATH, config.assets.tianji_usd, config.assets.tianji_default_prim)
    transform = config.transforms["world_to_tianji"]
    _pose(root, transform.translation_m, transform.quaternion_wxyz)
    _attach_hand(stage, config)
    material = UsdShade.Material.Define(stage, "/World/TeleopContactMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(parameters.static_friction)
    physics_material.CreateDynamicFrictionAttr(parameters.dynamic_friction)
    physics_material.CreateRestitutionAttr(0.0)
    _author_colliders(stage, material, parameters, arm_collision)
    _tool_visuals(stage, config)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation.CreateEnabledSelfCollisionsAttr(False)
            articulation.CreateSolverPositionIterationCountAttr(32)
            articulation.CreateSolverVelocityIterationCountAttr(4)
    topology = validate_teleop_topology(stage)
    robot = Articulation(ArticulationCfg(
        prim_path=ROBOT_PATH, spawn=None, articulation_root_prim_path="/root_joint",
        init_state=ArticulationCfg.InitialStateCfg(pos=transform.translation_m, rot=transform.quaternion_wxyz),
        actuators={
            "arms": ImplicitActuatorCfg(joint_names_expr=["Joint[1-7]_[LR]"], stiffness=400.0, damping=40.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["r_.*"], stiffness=20.0, damping=0.5),
        }))
    light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.82, 0.86))
    light.func("/World/WorkcellLight", light)
    for spec in static:
        shape = _shape(spec, False, parameters)
        shape.func(spec.path, shape, translation=spec.translation, orientation=spec.orientation)
    objects = {}
    for spec in dynamic:
        shape = _shape(spec, True, parameters)
        objects[spec.name] = RigidObject(RigidObjectCfg(prim_path=spec.path, spawn=shape,
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.translation, rot=spec.orientation)))
        body = stage.GetPrimAtPath(spec.path)
        # PhysX GPU reports per-body CCD unsupported. Enable only for a runner
        # that also selects a supported CPU pipeline + scene CCD explicitly.
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateEnableCCDAttr(bool(enable_ccd))
    metadata = dict(scene_mode="SIM_ONLY_DYNAMIC_EXPERIMENT", topology=topology,
        usable_for_robot_safety=False, calibrated_for_sim_to_real=False,
        task_grasp_acceptance="NOT_VERIFIED", mount_transform="PROVISIONAL_PREVIEW_TRANSFORM",
        hand_collision="27_VISUAL_MESH_CONVEX_HULLS_APPROXIMATE",
        arm_collision="PER_BODY_LOCAL_AABB_APPROXIMATE" if arm_collision else "DISABLED",
        self_collision=False, task_body_ccd_enabled=bool(enable_ccd),
        ccd_policy="CPU_ONLY_WHEN_RUNNER_EXPLICITLY_CONFIGURED" if enable_ccd else "DISABLED_GPU_UNSUPPORTED_USE_SMALL_DT",
        camera_adapter_physics="VISUAL_ONLY_MASS_AND_CONTACT_OMITTED",
        dummy_tip_marker_mass_kg=1.0e-6, contact_parameters=vars(parameters),
        dynamic_objects=sorted(objects), physical_state_updates="ARTICULATION_DRIVES_NOT_HAND_TELEPORT",
        workcell_profile=profile_metadata)
    root.SetCustomDataByKey("teleopStatus", "EXPERIMENTAL_NOT_CALIBRATED_NOT_ROBOT_SAFE")
    root.SetCustomDataByKey("selfCollisionValidated", False)
    return TeleopScene(robot, objects, metadata)


def create_rgb_only_cameras(scene, *, width=848, height=480):
    """Optional independent RGB rig; no changes to legacy camera or dynamics."""
    from .camera_rig import RGBOnlyCameraRig
    return RGBOnlyCameraRig(scene, robot_path=ROBOT_PATH, wrist_path=D405_PATH, width=width, height=height)


def create_episode_cameras(*, width=848, height=480):
    """Attach render sensors without modifying robot, table or mount geometry.

    Call before ``sim.reset()``. The caller positions CentralCamera after reset
    using its explicit provisional eye/target. D405 retains the original wrist
    prim transform; importantly its latest world pose is refreshed per frame.
    These ideal pinholes are not RealSense stereo/firmware emulation or physical
    calibration, and the new central camera has no body collision or mass.
    """

    from isaaclab.sensors import Camera, CameraCfg

    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(D405_CAMERA_PATH)
    before = UsdGeom.Xformable(prim).GetLocalTransformation()
    if not sim_utils.standardize_xform_ops(prim):
        raise RuntimeError("D405 camera transform cannot be made canonical")
    after = UsdGeom.Xformable(prim).GetLocalTransformation()
    if max(abs(before[i][j]-after[i][j]) for i in range(4) for j in range(4)) > 1e-10:
        raise RuntimeError("canonical camera ops changed the baseline transform")
    relative = Gf.Transform(_world(stage, D405_CAMERA_PATH) * _world(stage, f"{ROBOT_PATH}/{RIGHT_BODY_NAME}").GetInverse())
    # OpenGL camera -Z/+Y to ROS optical +Z/-Y is a local 180-degree X rotation.
    ros_q = relative.GetRotation().GetQuat() * Gf.Quatd(0., Gf.Vec3d(1., 0., 0.))
    relative_ros_pose = [*relative.GetTranslation(), ros_q.GetReal(), *ros_q.GetImaginary()]
    common = dict(width=width, height=height, update_period=0.0,
                  data_types=["rgb", "distance_to_image_plane"],
                  depth_clipping_behavior="none")
    # Camera's CPU XformPrimView falls back to USD, which does not reflect moving
    # PhysX bodies while physics.updateToUsd=False. The renderer reads Fabric;
    # pose telemetry must instead compose current articulation Link7_R pose with
    # this unchanged static child transform. Never record a stale initial pose.
    cameras = {"D405": Camera(CameraCfg(prim_path=D405_CAMERA_PATH, spawn=None,
                                         update_latest_camera_pose=False, **common))}
    UsdGeom.Xform.Define(sim_utils.get_current_stage(), "/World/Workcell/CameraSensors/CentralCamera")
    cameras["CentralCamera"] = Camera(CameraCfg(prim_path=CENTRAL_CAMERA_PATH,
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0,
                                        clipping_range=(0.05, 5.0)), update_latest_camera_pose=True, **common))
    specs = {
        "D405": {"prim_path": D405_CAMERA_PATH, "clipping_range": [0.07, 3.0],
            "intrinsic_status": "NOMINAL_PINHOLE_NOT_REALSENSE_STEREO_OR_CALIBRATION",
            "extrinsic_status": "PROVISIONAL_V1_WRIST_MOUNT_NOT_HAND_EYE_CALIBRATED",
            "parent_body": RIGHT_BODY_NAME, "parent_to_camera_ros_pose": relative_ros_pose,
            "pose_source": "CURRENT_ARTICULATION_LINK_POSE_TIMES_FIXED_AUTHORED_CAMERA_CHAIN"},
        "CentralCamera": {"prim_path": CENTRAL_CAMERA_PATH, "clipping_range": [0.05, 5.0],
            "intrinsic_status": "PROVISIONAL_PINHOLE_PHYSICAL_CENTRAL_MODEL_NOT_ASSERTED",
            "extrinsic_status": "PROVISIONAL_COLUMN_CENTER_LOOK_AT_TABLE_NOT_SURVEYED",
            "eye_m": [-0.35, 0.0, 1.46], "target_m": [-0.35, 0.65, 0.74]},
    }
    return cameras, specs
