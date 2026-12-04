"""Local, fixed SAPG pregrasp scene adapter; no policy, devices or networking."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = ROOT / "configs/teleop/sapg_snapshot"


def load_sapg_scene():
    manifest = json.loads((CONFIG_DIR / "provenance.json").read_text())
    for item in manifest["files"]:
        path = (ROOT / item["destination"]).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != item["destination_sha256"]:
            raise ValueError("SAPG scene snapshot missing, changed or outside project: " + item["destination"])
    config = json.loads((CONFIG_DIR / "tabletop_pregrasp_v1.json").read_text())
    expected = {f"Joint{i}_{side}" for side in ("L", "R") for i in range(1, 8)}
    from .protocol import WUJI_JOINT_NAMES
    expected.update(WUJI_JOINT_NAMES)
    joints = config["joint_position_rad_by_name"]
    if set(joints) != expected or any(type(v) not in (int, float) or not math.isfinite(v) for v in joints.values()):
        raise ValueError("SAPG initial pose must explicitly name all 34 finite joint angles")
    if config["solve_initial_arm_pose"] or config["wrist_camera_enabled"]:
        raise ValueError("SAPG snapshot must use its fixed pose and no wrist camera")
    return config, manifest


def import_snapshot():
    source = ROOT / "source/sapg_scene_snapshot"
    existing = sys.modules.get("sapg_scene_snapshot")
    if existing and not Path(existing.__file__).resolve().is_relative_to(source):
        raise ValueError("SAPG scene package imported from another checkout")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def create_sapg_scene(config, manifest, *, flat_sticks=False, end_supports=False, table_toward_robot_m=0.):
    import_snapshot()
    from sapg_scene_snapshot.scene.isaac_scene import create_video_scene
    from sapg_scene_snapshot.scene import geometry
    from .pickup_experiment import flat_sided_tapered_mesh
    parameters = dict(config["workspace_parameters"])
    if not math.isfinite(table_toward_robot_m) or not 0 <= table_toward_robot_m <= .10:
        raise ValueError('table shift must be within 0 to 0.10 metres')
    for key in ('table_center_xy_m', 'stick_center_xy_m'):
        parameters[key] = [parameters[key][0], parameters[key][1]-table_toward_robot_m]
    original_mesh = geometry.tapered_mesh
    from sapg_scene_snapshot.scene import tabletop_workcell
    from .stick_supports import supported_sticks
    original_workcell = tabletop_workcell.build_tabletop_workcell
    if end_supports:
        if not flat_sticks:
            raise ValueError('end supports require flat sticks')
        def build_supported(*args, **kwargs):
            return supported_sticks(*original_workcell(*args, **kwargs))
        tabletop_workcell.build_tabletop_workcell = build_supported
    if flat_sticks:
        parameters["proximal_diameter_m"] *= 1.3
        parameters["distal_diameter_m"] *= 1.3
        geometry.tapered_mesh = flat_sided_tapered_mesh
    try:
        scene = create_video_scene(workcell_profile="tabletop-acquire-v1",
            workspace_parameters=parameters, num_envs=1,
            hand_self_collision=True, contact_sensors=False,
            wrist_camera_enabled=False, mounted_cameras=False)
    finally:
        geometry.tapered_mesh = original_mesh
        tabletop_workcell.build_tabletop_workcell = original_workcell
    # Source metadata has tuples for compound-neighbor pairs. Convert our
    # producer output to native JSON; do not relax EpisodeWriter validation.
    scene.metadata = json.loads(json.dumps(scene.metadata, allow_nan=False))
    scene.metadata['table_translation_experiment'] = {
        'world_xyz_m': [0., -table_toward_robot_m, 0.],
        'scope': 'TABLE_LEGS_STICKS_AND_SUPPORTS_TOGETHER_ROBOT_UNCHANGED',
        'reachability_verified': False}
    scene.metadata["flat_sticks_experiment"] = {"enabled": flat_sticks,
        "override_source_shape_metadata": flat_sticks,
        "shape": "TWO_FLATS_CIRCULAR_SIDES" if flat_sticks else "SOURCE_ROUND",
        "diameter_scale": 1.3 if flat_sticks else 1.,
        "flat_thickness_fraction_of_width": .75 if flat_sticks else 1.,
        "mass_policy": "SOURCE_ROUND_VOLUME_MASS_RETAINED_AFTER_FLATTENING_NOT_MEASURED",
        "grasp_verified": False}
    scene.metadata["sapg_teleop_import"] = {
        "source_commit": manifest["source_commit"], "source_checkout": manifest["source_checkout"],
        "snapshot_manifest": str(CONFIG_DIR / "provenance.json"),
        "initial_pose": "EXACT_SOURCE_34_JOINTS_PREGRASP_NOT_ALREADY_GRASPED",
        "differences_from_training": ["ONE_ENVIRONMENT_NO_RANDOMIZATION_NO_POLICY_NO_REWARD",
            "ARMS_FIXED_HAND_TARGETS_FROM_GLOVE_WITH_0.5_RAD_S_RATE_LIMIT",
            "CONTACT_SENSORS_AND_TRAINING_SUCCESS_EVALUATOR_NOT_STARTED",
            "TELEOP_F8_FRESHNESS_AND_NAME_BASED_HAND_LIMIT_GATES_RETAINED"],
        "human_glove_verified": False, "grasp_verified": False,
    }
    return scene
