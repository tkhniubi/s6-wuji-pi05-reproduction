"""54-axis Tianji + two official Wuji Beta2 hands. Import after AppLauncher."""
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ..composite_config import load_composite_config
from ..teleop.asset_plan import ROBOT_PATH, ContactParameters, dynamic_workcell_specs
from ..teleop.sim_assets import TeleopScene, _reference, _pose, _world, _matrix_pose, _bind_contact, _shape
from ..sim import assert_control_bridges_disabled

ROOT = Path(__file__).resolve().parents[4]
HAND_PATHS = {s: f"{ROBOT_PATH}/Wuji_{s}" for s in ("left", "right")}
WRIST_COLLISION_PROFILE = dict(max_convex_hulls=256, hull_vertex_limit=128,
    voxel_resolution=8000000, error_percentage=.01, min_thickness_m=.00001,
    shrink_wrap=True, rest_offset_m=.00015, contact_offset_m=.001)


def dual_workcell_specs(table_top_z_m=None):
    """Task objects start on the table, not 14 cm above it as in old preview."""
    from dataclasses import replace
    static,dynamic=dynamic_workcell_specs(load_composite_config(),ContactParameters(),profile='baseline')
    table=next(s for s in static if s.path.endswith('/Table/Top'))
    top=table.translation[2]+table.size[2]/2
    if table_top_z_m is not None:
        top=float(table_top_z_m)
        adjusted=[]
        for spec in static:
            if spec.path.endswith('/Table/Top'):
                spec=replace(spec,translation=(*spec.translation[:2],top-spec.size[2]/2))
            elif '/Table/Leg' in spec.path:
                height=top-table.size[2]
                spec=replace(spec,size=(*spec.size[:2],height),translation=(*spec.translation[:2],height/2))
            adjusted.append(spec)
        static=adjusted
    corrected=[]
    for spec in dynamic:
        if spec.shape=='capsule':
            # Lay the capsule on its side. USD capsule height is the central
            # cylinder length; its hemispherical end caps add two radii.
            spec=replace(spec,orientation=(math.sqrt(.5),0.,math.sqrt(.5),0.))
        half_height=spec.size[2]/2 if spec.shape=='cuboid' else spec.radius
        corrected.append(replace(spec,translation=(*spec.translation[:2],top+half_height+.002)))
    return static,corrected


class DualScene(TeleopScene):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.task_runtime=None
        if (self.metadata.get('task') or {}).get('cutting'):
            from ..dex_tasks.scissors_runtime import ScissorsRuntime
            self.task_runtime=ScissorsRuntime(self)

    def write_data_to_sim(self):
        if self.task_runtime:self.task_runtime.before_step()
        super().write_data_to_sim()

    def update(self,dt):
        super().update(dt)
        if self.task_runtime:self.task_runtime.after_step(dt)

    @property
    def camera_path(self):
        return self.metadata["cameras"]["streams"]["global"]["prim_path"]


def attach_hand(stage, side, asset, mount):
    source = Usd.Stage.Open(str(asset))
    if not source or not source.GetDefaultPrim():
        raise RuntimeError(f"missing official {side} hand; run prepare_dual_assets.py")
    hand = _reference(stage, HAND_PATHS[side], asset, str(source.GetDefaultPrim().GetPath()))
    letter = side[0]
    flange = f"{ROBOT_PATH}/Link7_{letter.upper()}"
    tip = f"{flange}/ee_link_{letter.upper()}"
    _pose(hand, mount.translation_m, mount.quaternion_wxyz)
    _matrix_pose(hand, UsdGeom.Xformable(hand).GetLocalTransformation() * _world(stage, tip) * _world(stage, ROBOT_PATH).GetInverse())
    removed = [0, 0]
    for prim in list(Usd.PrimRange(hand)):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            removed[0] += 1
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.Joint(prim)
            if not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets():
                prim.SetActive(False)
                removed[1] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.MassAPI(prim).GetMassAttr().Get() == 0:
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(1e-6)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-10))
    if removed != [1, 1]:
        raise RuntimeError(f"unexpected {side} hand anchor topology: {removed}")
    body = f"{HAND_PATHS[side]}/{letter}_mount"
    frame = Gf.Transform(_world(stage, body) * _world(stage, flange).GetInverse())
    q = frame.GetRotation().GetQuat()
    joint = UsdPhysics.FixedJoint.Define(stage, f"{ROBOT_PATH}/joints/wuji_{side}_weld")
    joint.CreateBody0Rel().SetTargets([Sdf.Path(flange)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*frame.GetTranslation()))
    joint.CreateLocalRot0Attr(Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary())))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateExcludeFromArticulationAttr(False)


def add_adapter_visuals(stage, config):
    """Show the existing provisional mount spacer; do not change physics."""
    adapter = config.adapter_proxy
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=(.3, .32, .35))
    paths = []
    for letter in ("L", "R"):
        path = f"{ROBOT_PATH}/Link7_{letter}/ee_link_{letter}/AdapterConcept"
        shape = sim_utils.CylinderCfg(radius=adapter.radius_m,
            height=adapter.axial_length_m, visual_material=material)
        shape.func(path, shape, translation=adapter.center_in_ee_m,
            orientation=(math.sqrt(.5), math.sqrt(.5), 0., 0.))
        prim = stage.GetPrimAtPath(path)
        prim.SetCustomDataByKey("mountStatus", "CONCEPT_VISUAL_ONLY_NOT_MEASURED")
        if any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
               for p in Usd.PrimRange(prim)):
            raise RuntimeError("adapter display unexpectedly adds physics")
        paths.append(path)
    return paths


def create_scene(camera_config=None, task_id=None, solver_iterations=(32,8), arm_velocity_limit=1.2):
    if not math.isfinite(arm_velocity_limit) or arm_velocity_limit <= 0:
        raise ValueError('arm_velocity_limit must be finite and positive')
    assert_control_bridges_disabled()
    cfg = load_composite_config()
    stage = sim_utils.get_current_stage()
    UsdGeom.Xform.Define(stage, "/World/Workcell")
    root = _reference(stage, ROBOT_PATH, cfg.assets.tianji_usd, cfg.assets.tianji_default_prim)
    tf = cfg.transforms["world_to_tianji"]
    _pose(root, tf.translation_m, tf.quaternion_wxyz)
    assets = {"right": cfg.assets.wuji_usd,
              "left": ROOT / "assets/generated/dual_teleop/left_with_mount/wujihand2_beta2.usd"}
    for side, asset in assets.items():
        attach_hand(stage, side, asset, cfg.transforms["ee_to_r_mount"])
    material = UsdShade.Material.Define(stage, "/World/DualContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(.8)
    physics.CreateDynamicFrictionAttr(.6)
    physics.CreateRestitutionAttr(0.)
    params = ContactParameters()
    counts = {"left_hand_colliders": 0, "right_hand_colliders": 0, "arm_colliders": 0,
              "revolute_joints": 0, "articulation_roots": 0, "world_fixed_joints": 0, "filtered_adjacent_pairs": 0}
    # Tianji imported visuals use instanceable mesh references. Author collision
    # in this composition layer only, never in a shared instance prototype.
    for prim in list(Usd.PrimRange(root)):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    # Contact geometry is convex per mesh, rather than whole-link AABB boxes.
    # Clear inherited cross-finger exclusions. The official asset also has
    # within-finger/joint-housing exclusions; preserve and report those rather
    # than falsely claiming that only direct neighbours were filtered.
    finger_tokens=("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
    removed_cross_finger=[]
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            continue
        relation=UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel()
        source_finger=next((f for f in finger_tokens if f in prim.GetName()),None)
        keep=[]
        for target in relation.GetTargets():
            target_finger=next((f for f in finger_tokens if f in target.name),None)
            if source_finger and target_finger and source_finger!=target_finger:
                removed_cross_finger.append([str(prim.GetPath()),str(target)])
            else:
                keep.append(target)
        relation.SetTargets(keep)
    for prim in list(Usd.PrimRange(root)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        if prim.IsA(UsdGeom.Mesh):
            # Official hands contain separate visual and collision twins.
            # Keep exactly one collision representation per hand link.
            if "/Wuji_" in str(prim.GetPath()) and "/visuals/" in str(prim.GetPath()):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                continue
            ancestor = prim.GetParent()
            while ancestor and ancestor != root and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                ancestor = ancestor.GetParent()
            if ancestor and ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                _bind_contact(prim, material, params)
                # A whole convex hull fills the wrist's mechanical cavity:
                # Link5/Link7 then falsely penetrate by ~50mm at rest. Preserve
                # that cavity with a union of convex pieces, not a pair filter.
                is_wrist = any(f"/Link{i}_{s}/" in str(prim.GetPath()) for i in (5, 7) for s in ("L", "R"))
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition" if is_wrist else "convexHull")
                if is_wrist:
                    decomposition=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                    decomposition.CreateMaxConvexHullsAttr(WRIST_COLLISION_PROFILE['max_convex_hulls'])
                    decomposition.CreateHullVertexLimitAttr(WRIST_COLLISION_PROFILE['hull_vertex_limit'])
                    decomposition.CreateVoxelResolutionAttr(WRIST_COLLISION_PROFILE['voxel_resolution'])
                    decomposition.CreateErrorPercentageAttr(WRIST_COLLISION_PROFILE['error_percentage'])
                    decomposition.CreateMinThicknessAttr(WRIST_COLLISION_PROFILE['min_thickness_m'])
                    decomposition.CreateShrinkWrapAttr(True)
                    # Small explicit contact skin covers measured <0.22 mm
                    # pairwise faceting gaps without filling the wrist cavity.
                    contact=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    contact.CreateRestOffsetAttr(WRIST_COLLISION_PROFILE['rest_offset_m'])
                    contact.CreateContactOffsetAttr(WRIST_COLLISION_PROFILE['contact_offset_m'])
                key = next((s+"_hand_colliders" for s, p in HAND_PATHS.items() if str(prim.GetPath()).startswith(p+"/")), "arm_colliders")
                counts[key] += 1
        if prim.IsA(UsdPhysics.RevoluteJoint):
            counts["revolute_joints"] += 1
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if a and b:
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a[0])).CreateFilteredPairsRel().AddTarget(b[0])
                counts["filtered_adjacent_pairs"] += 1
            elif prim.IsA(UsdPhysics.FixedJoint):
                counts["world_fixed_joints"] += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            counts["articulation_roots"] += 1
            api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            api.CreateEnabledSelfCollisionsAttr(True)
            api.CreateSolverPositionIterationCountAttr(solver_iterations[0])
            api.CreateSolverVelocityIterationCountAttr(solver_iterations[1])
    if (counts["revolute_joints"], counts["articulation_roots"], counts["world_fixed_joints"]) != (54, 1, 1):
        raise RuntimeError(f"invalid dual topology: {counts}")
    if min(counts[k] for k in ("left_hand_colliders", "right_hand_colliders", "arm_colliders")) < 1:
        raise RuntimeError(f"missing contact shapes: {counts}")
    # The camera module authors the replacement provisional flange on each
    # existing mount body. The original 18 mm fixed-joint transform is retained.
    adapter_paths = [HAND_PATHS[s]+f"/{s[0]}_mount/CameraBracket/SteppedFlange" for s in ("left","right")]
    robot = Articulation(ArticulationCfg(prim_path=ROBOT_PATH, spawn=None, articulation_root_prim_path="/root_joint",
        init_state=ArticulationCfg.InitialStateCfg(pos=tf.translation_m, rot=tf.quaternion_wxyz),
        actuators={
            "arms": ImplicitActuatorCfg(joint_names_expr=["Joint[1-7]_[LR]"], stiffness=400., damping=40., velocity_limit_sim=arm_velocity_limit),
            "hands": ImplicitActuatorCfg(joint_names_expr=["[lr]_.*"], stiffness=8., damping=.3,
                velocity_limit_sim=2.0, armature=.001),
        }))
    table_top=None
    if task_id:
        from ..dex_tasks.catalog import load_task
        table_top=load_task(task_id)['parameters']['table_top_z_m']
    static, dynamic = dual_workcell_specs(table_top)
    table_spec=next(s for s in static if s.path.endswith('/Table/Top'))
    for spec in static:
        shape = _shape(spec, False, params)
        shape.func(spec.path, shape, translation=spec.translation, orientation=spec.orientation)
    objects = {}
    for spec in ([] if task_id else dynamic):
        shape = _shape(spec, True, params)
        objects[spec.name] = RigidObject(RigidObjectCfg(prim_path=spec.path, spawn=shape,
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.translation, rot=spec.orientation)))
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(spec.path)).CreateThresholdAttr(0.)
    task = None
    if task_id:
        from ..dex_tasks.build import build_task
        objects, task = build_task(stage, task_id)
    light = sim_utils.DomeLightCfg(intensity=2000., color=(.85, .85, .85))
    light.func("/World/DualLight", light)
    if task_id:
        from ..dex_tasks.visuals import improve_workbench
        improve_workbench(stage,static)
    from .cameras import author_rig, DEFAULT_CONFIG
    cameras = author_rig(stage, camera_config or DEFAULT_CONFIG)
    return DualScene(robot, objects, {
        "topology": counts, "self_collision": True, "joint_neighbours_filtered": True,
        "task": task,
        "table_top_z_m": table_spec.translation[2]+table_spec.size[2]/2,
        "removed_inherited_cross_finger_filters": removed_cross_finger,
        "filter_policy": "DIRECT_JOINT_NEIGHBOURS_PLUS_INHERITED_WITHIN_FINGER_HOUSING_EXCEPTIONS; CROSS_FINGER_ENABLED",
        "collision_geometry": "HAND_MESH_HULL_ARM_HULL_WRIST5_7_SHRINKWRAP256_0_15MM_SKIN",
        "wrist_collision_profile": WRIST_COLLISION_PROFILE,
        "articulation_solver_iterations": list(solver_iterations),
        "hand_mounts": "18mm_ADAPTER_PROVISIONAL_NOT_MEASURED",
        "adapter_visuals": {"paths": adapter_paths, "thickness_m": cfg.adapter_proxy.axial_length_m,
            "physics": "PROVISIONAL_CAMERA_FLANGE_COLLIDER_ON_EXISTING_MOUNT_BODY", "dimensions_measured": False},
        "hand_motor_reflected_inertia_kg_m2": .001,
        "actuator_calibration": "SIMULATION_STARTING_PARAMETERS_NOT_IDENTIFIED_ON_HARDWARE",
        "object_initialization": "TABLETOP_PLUS_2MM_SETTLING_CLEARANCE_CAPSULE_HORIZONTAL; ORIGINAL_PREVIEW_AND_RL_CONFIG_UNCHANGED",
        "cameras": cameras,
        "physics_hz": 240, "robot_output": "ISAAC_ARTICULATION_ONLY", "real_hardware_command_count": 0,
        "left_asset": str(assets["left"]), "right_asset": str(assets["right"]),
    })
