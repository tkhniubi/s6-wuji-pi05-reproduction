"""Optional RGB-only virtual D405/D455 rig, using reviewed research coordinates.

Configuration loads without Isaac. Sensor objects are built only after the caller
starts Kit. Historical device internals are not measured robot mount transforms.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import uuid

from .camera_runtime import LatestRGBPair

CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs/teleop/camera_realsense_rgb_v1.json"


def load_camera_profile(path=None):
    cfg = json.loads(Path(path or CONFIG_PATH).read_text())
    if (cfg.get("schema") != "chopsticks.teleop_rgb_camera_profile.v1"
            or cfg.get("profile") != "realsense-rgb-v1" or cfg.get("head_parent_body") != "Link_Stand"):
        raise ValueError("unsupported RGB camera profile or parent body")
    def vector(values, length):
        if (not isinstance(values, list) or len(values) != length
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values)):
            raise ValueError("camera fields require finite numeric vectors")
        return values
    for name in ("head_bottom_screw_translation_m", "head_camera_link_rpy_deg", "head_screw_to_camera_link_translation_m"):
        vector(cfg.get(name), 3)
    near, far = vector(cfg.get("clipping_range_m"), 2)
    if not 0 < near < far <= 100 or cfg.get("reference_resolution") != [848, 480]:
        raise ValueError("invalid clipping or historical image resolution")
    if set(cfg.get("cameras", {})) != {"D405", "D455"}:
        raise ValueError("both camera parameter records are required")
    for entry in cfg["cameras"].values():
        k = vector(entry.get("historical_color_K"), 9)
        vector(entry.get("historical_color_D"), 5)
        vector(entry.get("depth_optical_from_color_translation_m"), 3)
        q = vector(entry.get("depth_optical_from_color_quaternion_wxyz"), 4)
        if (k[0] <= 0 or k[4] <= 0 or not 0 <= k[2] < 848 or not 0 <= k[5] < 480
                or [k[i] for i in (1, 3, 6, 7, 8)] != [0, 0, 0, 0, 1]
                or abs(sum(x*x for x in q)-1.) > 1e-6):
            raise ValueError("invalid historical projection or internal rotation")
    return cfg


def native_projection(config, model, width, height):
    """Centered square-pixel render matrix; never mislabeled as historical K."""
    if model not in ("D405", "D455") or any(type(x) is not int or not 64 <= x <= 1920 for x in (width, height)):
        raise ValueError("unsupported camera or bounded RGB resolution")
    fx = config["cameras"][model]["historical_color_K"][0] * width/848
    return [fx, 0., width/2, 0., fx, height/2, 0., 0., 1.]


def author_rgb_camera_rig(stage, *, robot_path, wrist_path, width, height, config=None):
    """Add two optical prims, preserving the old D405 and all physical assets."""
    from pxr import Gf, UsdGeom
    cfg = config or load_camera_profile()
    def q(values):
        return Gf.Quatd(values[0], Gf.Vec3d(*values[1:]))
    def pose(prim, xyz, quat):
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*xyz))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat)
    old = stage.GetPrimAtPath(wrist_path + "/Camera")
    stand = stage.GetPrimAtPath(robot_path + "/Link_Stand")
    if not old.IsValid() or not stand.IsValid():
        raise RuntimeError("RGB rig requires the reviewed wrist camera and fixed stand")
    head_path = robot_path + "/Link_Stand/TeleopRGBRig"
    if stage.GetPrimAtPath(head_path).IsValid() or stage.GetPrimAtPath(wrist_path + "/RGBProfileCamera").IsValid():
        raise RuntimeError("RGB rig already exists")
    flip = q([0., 1., 0., 0.])
    wrist_depth = Gf.Transform(UsdGeom.Xformable(old).GetLocalTransformation())
    head = UsdGeom.Xform.Define(stage, head_path).GetPrim()
    angles = cfg["head_camera_link_rpy_deg"]
    rot = [Gf.Rotation(Gf.Vec3d(*axis), a).GetQuat() for axis, a in zip(((1,0,0), (0,1,0), (0,0,1)), angles)]
    pose(head, cfg["head_bottom_screw_translation_m"], rot[2]*rot[1]*rot[0])
    head.SetCustomDataByKey("mountStatus", cfg["mount_status"])
    head.SetCustomDataByKey("visualStatus", cfg["head_visual_status"])
    link_path = head_path + "/VirtualD455CameraLink"
    pose(UsdGeom.Xform.Define(stage, link_path).GetPrim(), cfg["head_screw_to_camera_link_translation_m"], q([1.,0.,0.,0.]))
    definitions = {
        "D405": (wrist_path + "/RGBProfileCamera", wrist_depth.GetTranslation(), wrist_depth.GetRotation().GetQuat()*flip, "Link7_R"),
        "D455": (link_path + "/RGBProfileCamera", Gf.Vec3d(0.), q([.5,-.5,.5,-.5]), "Link_Stand")}
    specs = {}
    cache = UsdGeom.XformCache()
    for model, (path, depth_p, depth_q, parent_name) in definitions.items():
        row = cfg["cameras"][model]
        color_p = depth_p + Gf.Rotation(depth_q).TransformDir(Gf.Vec3d(*row["depth_optical_from_color_translation_m"]))
        color_q = depth_q*q(row["depth_optical_from_color_quaternion_wxyz"])
        camera = UsdGeom.Camera.Define(stage, path)
        pose(camera.GetPrim(), color_p, color_q*flip)
        k = native_projection(cfg, model, width, height)
        camera.CreateFocalLengthAttr(24.)
        camera.CreateHorizontalApertureAttr(24.*width/k[0])
        camera.CreateVerticalApertureAttr(24.*height/k[4])
        camera.CreateClippingRangeAttr(Gf.Vec2f(*cfg["clipping_range_m"]))
        camera.GetPrim().SetCustomDataByKey("projectionStatus", cfg["projection_status"])
        cache.Clear()
        relative = Gf.Transform(cache.GetLocalToWorldTransform(camera.GetPrim()) *
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(robot_path + "/" + parent_name)).GetInverse())
        ros_q = relative.GetRotation().GetQuat()*flip
        specs[model] = {"prim_path": path, "parent_body": parent_name, "width": width, "height": height,
            "parent_to_optical_ros_wxyz": [*relative.GetTranslation(), ros_q.GetReal(), *ros_q.GetImaginary()],
            "requested_render_K": k, "historical_color_K_848x480": row["historical_color_K"],
            "historical_color_D_not_applied": row["historical_color_D"], "output_distortion_D": [0.]*5,
            "projection_status": cfg["projection_status"], "mount_status": cfg["mount_status"],
            "clipping_range_m": cfg["clipping_range_m"], "data_types": ["rgb"]}
    return {"profile": cfg["profile"], "streams": specs, "provenance": cfg["provenance"],
            "head_visual_status": cfg["head_visual_status"], "installation_calibrated": False,
            "adds_mass_or_collision": False, "old_wrist_camera_modified": False}


class RGBOnlyCameraRig:
    """Two reusable render sensors and a bounded owned CPU latest-frame pair."""

    def __init__(self, scene, *, robot_path, wrist_path, width, height):
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        self.scene = scene
        self.spec = author_rgb_camera_rig(sim_utils.get_current_stage(), robot_path=robot_path,
                                         wrist_path=wrist_path, width=width, height=height)
        self.spec["scene_epoch"] = uuid.uuid4().hex
        self.cameras = {}
        for model, row in self.spec["streams"].items():
            if not sim_utils.standardize_xform_ops(sim_utils.get_current_stage().GetPrimAtPath(row["prim_path"])):
                raise RuntimeError("RGB optical transform cannot be standardized")
            self.cameras[model] = Camera(CameraCfg(prim_path=row["prim_path"], spawn=None,
                width=width, height=height, update_period=0., data_types=["rgb"], update_latest_camera_pose=False))
        self.cache = LatestRGBPair()
        self.relative = {}
        self.source_frames = {}

    def capture(self, *, dt, step, sim_time_s):
        import torch
        from isaaclab.utils.math import combine_frame_transforms
        frames, poses = {}, {}
        refresh_s = copy_s = 0.
        for model, camera in self.cameras.items():
            started = time.monotonic()
            camera.update(dt, force_recompute=True)
            rgb = camera.data.output["rgb"][0]
            frame_id = int(camera.frame[0])
            if frame_id <= self.source_frames.get(model, -1):
                raise RuntimeError("RGB sensor returned a stale buffer refresh counter")
            refresh_s += time.monotonic()-started
            started = time.monotonic()
            # CPU outputs also need an owned copy: the sensor can reuse storage.
            frames[model] = rgb[..., :3].contiguous().cpu().numpy().copy()
            frames[model].setflags(write=False)
            copy_s += time.monotonic()-started
            row = self.spec["streams"][model]
            if frames[model].shape != (row["height"], row["width"], 3):
                raise RuntimeError(f"{model} RGB shape does not match its requested profile")
            if frames[model].min() == frames[model].max():
                raise RuntimeError(f"{model} RGB is constant; no valid scene image")
            self.source_frames[model] = frame_id
            if model not in self.relative:
                row["sensor_output_device"] = str(rgb.device)
                row["explicit_tensor_to_host_transfer"] = bool(rgb.is_cuda)
                row["render_K_readback"] = camera.data.intrinsic_matrices[0].cpu().reshape(-1).tolist()
                self.relative[model] = torch.tensor([row["parent_to_optical_ros_wxyz"]], device=rgb.device)
            parent = self.scene.robot.data.body_link_pose_w[:, self.scene.robot.body_names.index(row["parent_body"])]
            relative = self.relative[model].to(device=parent.device, dtype=parent.dtype)
            p, q = combine_frame_transforms(parent[:, :3], parent[:, 3:7], relative[:, :3], relative[:, 3:7])
            poses[model] = torch.cat((p, q), dim=-1)[0].cpu().tolist()
        self.cache.publish(frames, step=step, sim_time_s=sim_time_s, wall_time_s=time.monotonic(),
                           refresh_s=refresh_s, copy_s=copy_s)
        self.cache.latest.update(poses_world_ros_wxyz=poses, sensor_buffer_refresh_ids=dict(self.source_frames),
                                scene_epoch=self.spec["scene_epoch"],
                                pose_source="CURRENT_PHYSX_PARENT_TIMES_FIXED_OPTICAL_CHAIN",
                                render_reference="SAME_COMPLETED_PHYSICS_TICK_AND_SYNCHRONOUS_RENDER")
        return self.cache.latest

    def save_snapshot(self, output_dir):
        """Explicit one-pair evidence export; no render, resampling or continuous I/O."""
        from PIL import Image
        sample = self.cache.latest
        if sample is None:
            raise RuntimeError("camera snapshot requires a captured RGB pair after warmup")
        output = Path(output_dir)
        paths = {model: output / f"{model.lower()}_rgb.png" for model in ("D405", "D455")}
        metadata_path = output / "rgb_camera_snapshot.json"
        if any(path.exists() for path in (*paths.values(), metadata_path)):
            raise FileExistsError("camera snapshot never overwrites existing evidence")
        for model, path in paths.items():
            with path.open("xb") as handle:
                Image.fromarray(sample["frames"][model]).save(handle, format="PNG")
        metadata = {key: value for key, value in sample.items() if key != "frames"}
        metadata.update(rig=self.spec, files={key: path.name for key, path in paths.items()},
                        scope="ONE_LATEST_SIMULATED_RGB_PAIR_NOT_CONTINUOUS_RECORDING",
                        extra_render_performed=False, task_region_visibility_verified=False)
        with metadata_path.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, allow_nan=False)
            handle.write("\n")
        return [path.name for path in (*paths.values(), metadata_path)]
