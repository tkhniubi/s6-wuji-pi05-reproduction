"""Three model-matched RGB sensors (optional diagnostic RGB-D); no physical SDK or robot I/O.

Housing size/mesh follows RealSense ROS 4.58.4. Mounts are simulation proposals.
Depth is renderer Z in the RGB optical frame, not simulated stereo matching.
"""
import json
import math
from pathlib import Path
import struct
import time
import zlib

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "configs/teleop/dual_realsense_rgbd.json"


def load_config(path=DEFAULT_CONFIG):
    cfg = json.loads(Path(path).read_text())
    if cfg["schema"] != "dual_realsense_rgbd.v1" or set(cfg["streams"]) != {"global", "left_wrist", "right_wrist"}:
        raise ValueError("expected one D455 and two named D405 streams")
    if cfg["resolution"] != [848, 480] or cfg["rate_hz"] != 30:
        raise ValueError("this profile implements 848x480 at 30 simulated Hz")
    for name, row in cfg["streams"].items():
        if row["model"] != ("D455" if name == "global" else "D405"):
            raise ValueError("model/role mismatch")
        if type(row.get('mount_visible', True)) is not bool:
            raise ValueError('mount_visible must be a boolean')
        for key in ("eye_m", "target_m", "up"):
            if len(row[key]) != 3 or not all(math.isfinite(x) for x in row[key]):
                raise ValueError("invalid camera mount")
        if name != "global" and row["eye_m"][1] * row["palm_sign"] <= .04:
            raise ValueError("wrist camera must be outside the palm side")
    return cfg


def _d455_mesh(stage, path):
    """Official mm STL -> camera_link meters, same visual transform as xacro."""
    from pxr import UsdGeom, Gf
    src = ROOT / "assets/source/upstream/realsense-ros-dual-cameras/realsense2_description/meshes/d455.stl"
    data = src.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50*n:
        raise ValueError("invalid pinned binary D455 STL")
    points = []
    # Rz(pi/2) Rx(pi/2): (x,y,z) -> (z,x,y).
    for i in range(n):
        v = struct.unpack_from("<12f", data, 84+50*i)
        for j in (3, 6, 9):
            x,y,z = v[j:j+3]
            # Nominal RGB center is 59 mm from the depth optical center.
            points.append(Gf.Vec3f(z*.001+.00465, x*.001-.0475+.059, y*.001))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3]*n)
    mesh.CreateFaceVertexIndicesAttr(list(range(3*n)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.27, .29, .31)])


def author_rig(stage, config_path=DEFAULT_CONFIG):
    from pxr import Gf, UsdGeom, UsdPhysics
    import isaaclab.sim as sim_utils
    from ..teleop.asset_plan import ROBOT_PATH
    from ..teleop.sim_assets import _matrix_pose
    cfg = load_config(config_path)
    specs = {}
    for name, row in cfg["streams"].items():
        if name == "global":
            parent = "/World" if row["parent"] == "world" else f"{ROBOT_PATH}/{row['parent']}"
            path = parent + "/HeadD455"
        else:
            parent = f"{ROBOT_PATH}/Wuji_{name.split('_')[0]}/{name[0]}_mount"
            path = parent + "/D405"
        mount = UsdGeom.Xform.Define(stage, path).GetPrim()
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*row["eye_m"]), Gf.Vec3d(*row["target_m"]), Gf.Vec3d(*row["up"])).GetInverse()
        _matrix_pose(mount, matrix)
        mount.SetCustomDataByKey("mountStatus", cfg["mount_status"])
        # camera_link (+X forward,+Y left,+Z up) in the OpenGL camera frame.
        housing = UsdGeom.Xform.Define(stage, path+"/Housing").GetPrim()
        _matrix_pose(housing, Gf.Matrix4d(0,0,-1,0, -1,0,0,0, 0,1,0,0, 0,0,0,1))
        if row["model"] == "D405":
            visual = UsdGeom.Xform.Define(stage, path+"/Housing/Visual").GetPrim()
            visual.GetReferences().AddReference(str(ROOT / "assets/usd/generated/d405_visual.usd"), "/D405Visual")
            center = (-.0078, -.009, 0.)
            # STL is monochrome: add the black front window and two optical
            # apertures (18 mm nominal baseline in the pinned D405 xacro).
            window=sim_utils.CuboidCfg(size=(.037,.035,.0004),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.018,.021,.025),roughness=.23))
            window.func(path+"/FrontWindow",window,translation=(.009,0,-.0039))
            for i,x in enumerate((0.,.018)):
                glass=sim_utils.CylinderCfg(radius=.0042,height=.0004,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.04,.08,.10),roughness=.12))
                glass.func(path+f"/OpticalAperture_{i}",glass,translation=(x,0,-.0043))
        else:
            _d455_mesh(stage, path+"/Housing/Visual")
            UsdGeom.Mesh(stage.GetPrimAtPath(path+"/Housing/Visual")).CreateDisplayColorAttr([Gf.Vec3f(.78,.80,.81)])
            center = (-.00845, -.0475+.059, 0.)
            # Official 124 mm housing; black front cover, with nominal IR and
            # RGB centers from the pinned xacro. These are cosmetic apertures.
            window=sim_utils.CuboidCfg(size=(.117,.023,.0003),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.012,.017,.021),roughness=.22))
            window.func(path+"/FrontWindow",window,translation=(-.0115,0,-.0048))
            for i,x in enumerate((-.059,0.,.036)):
                glass=sim_utils.CylinderCfg(radius=.0055,height=.0003,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.035,.065,.075),roughness=.12))
                glass.func(path+f"/OpticalAperture_{i}",glass,translation=(x,0,-.0050))
        # Collision envelope on the existing rigid mount, no extra joint/body.
        box = sim_utils.CuboidCfg(size=tuple(row["body_size_m"]), collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.))
        collider = path+"/Housing/CollisionEnvelope"
        box.func(collider, box, translation=center)
        UsdGeom.Imageable(stage.GetPrimAtPath(collider)).CreateVisibilityAttr("invisible")
        if name != "global":
            from .mounts import add_compact_mount
            add_compact_mount(stage,parent,path,row,matrix)
        elif row.get("mount_design") == "CENTRAL_BASE_UPRIGHT_LOCKED_TILT_VIDEO6":
            from .mounts import add_global_mast
            add_global_mast(stage,parent,path,row,matrix)
        camera = UsdGeom.Camera.Define(stage, path+"/Camera")
        camera.CreateFocalLengthAttr(24.)
        fx = row["reference_color_K"][0]
        camera.CreateHorizontalApertureAttr(24.*848/fx)
        camera.CreateVerticalApertureAttr(24.*480/fx)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 10.))
        sim_utils.standardize_xform_ops(camera.GetPrim())
        # ROS optical +X right,+Y down,+Z forward.
        optical = Gf.Transform(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1,0,0),180))*matrix)
        q = optical.GetRotation().GetQuat()
        specs[name] = dict(row, prim_path=path+"/Camera", parent_body=row["parent"],
            parent_to_optical_wxyz=[*optical.GetTranslation(),q.GetReal(),*q.GetImaginary()],
            render_K=[fx,0,424.,0,fx,240.,0,0,1], output_D=[0.]*5,
            width=848, height=480, collision_envelope=True)
    return {"config": cfg, "streams": specs, "mount_calibrated": False,
        "depth_model": "IDEAL_RGB_ALIGNED_OPTICAL_Z_WITH_RANGE_MASK_NOT_STEREO",
        "mass_model": "EXISTING_MOUNT_INERTIA_UNCHANGED_CAMERA_PAYLOAD_NOT_IDENTIFIED"}


class ThreeCameraRig:
    def __init__(self, scene, *, record=False, output=None, preview=True, mode="rgb", diagnostics_hz=1., backend="separate"):
        from isaaclab.sensors import Camera, CameraCfg
        if mode not in ("rgb", "rgbd"):
            raise ValueError("camera mode must be rgb or rgbd")
        self.mode = mode
        self.diagnostics_period = max(8, round(240/diagnostics_hz))
        self.last_diagnostic_step = -self.diagnostics_period
        self.last_preview_wall = 0.
        self.scene, self.spec = scene, scene.metadata["cameras"]
        self.spec["active_modalities"] = ["rgb"] if mode == "rgb" else ["rgb", "depth_m", "depth_valid"]
        self.backend = backend
        self.render_poses = None
        data_types = ["rgba"] if mode == "rgb" else ["rgba", "distance_to_image_plane"]
        if backend == "tiled":
            from isaaclab.sensors import TiledCameraCfg
            from .tiled_readback import make_tiled_camera
            from pxr import UsdGeom
            import isaaclab.sim as sim_utils
            stage = sim_utils.get_current_stage()
            for name, spec in self.spec["streams"].items():
                original = UsdGeom.Camera(stage.GetPrimAtPath(spec["prim_path"]))
                proxy = UsdGeom.Camera.Define(stage, "/World/TeleopSensors/"+name+"/Camera")
                for attr in original.GetPrim().GetAttributes():
                    if not attr.GetName().startswith("xform") and attr.HasAuthoredValueOpinion():
                        proxy.GetPrim().CreateAttribute(attr.GetName(),attr.GetTypeName()).Set(attr.Get())
                sim_utils.standardize_xform_ops(proxy.GetPrim())
            self.tiled_camera = make_tiled_camera(TiledCameraCfg(prim_path="/World/TeleopSensors/.*/Camera",
                spawn=None,width=848,height=480,update_period=0.,data_types=data_types,
                update_latest_camera_pose=False))
            self.cameras = {name: self.tiled_camera for name in self.spec["streams"]}
            self.camera_indices = None
        else:
            self.cameras = {name: Camera(CameraCfg(prim_path=spec["prim_path"], spawn=None,
                width=848, height=480, update_period=0., data_types=data_types,
                update_latest_camera_pose=False)) for name,spec in self.spec["streams"].items()}
            self.camera_indices = {name: 0 for name in self.cameras}
        self.spec["render_backend"] = backend
        self.record, self.output = record, output
        self.count = 0
        self.first_wall = self.last_wall = None
        self.latest = None
        self.preview = None
        self.statistics = {}
        self.coverage = {}
        self.global_coverage = {}
        if preview:
            self.preview = CameraPreview()
        self.snapshot_writer = None
        self.writer = None
        self.record_root = output if record else None
        self.record_start_count = 0
        if output:
            (output/"cameras").mkdir()
            if record:
                from chopsticks_lab.dex_tasks.camera_writer import CameraArrayWriter
                self.writer=CameraArrayWriter(output/"cameras")
            else:
                from chopsticks_lab.dex_tasks.camera_writer import CameraArrayWriter
                self.snapshot_writer = CameraArrayWriter(output/"cameras", capacity=2)
        # Conservative box corners cover every task object, including both
        # ends of each stick. Table corners refer to the actual scene geometry.
        from .scene import dual_workcell_specs
        import itertools
        static,dynamic=dual_workcell_specs(scene.metadata.get('table_top_z_m'))
        table=next(s for s in static if s.path.endswith("/Table/Top"))
        self.table_corners=[(table.translation[0]+x*table.size[0]/2,
            table.translation[1]+y*table.size[1]/2,table.translation[2]+table.size[2]/2)
            for x,y in itertools.product((-1,1),repeat=2)]
        self.object_local_corners={}
        for s in dynamic:
            if s.shape=="cuboid":
                half=[a/2 for a in s.size]
            else:
                half=[s.radius,s.radius,s.height/2+(s.radius if s.shape=="capsule" else 0.)]
            self.object_local_corners[s.name]=[[a*b for a,b in zip(signs,half)]
                for signs in itertools.product((-1,1),repeat=3)]
        if scene.metadata.get("task"):
            self.object_local_corners=scene.metadata["task"]["local_bounds_corners"]

    def prepare_render(self):
        """Update optical proxies at the completed physics step before rendering.

        Only main-thread USD writes here; writer threads never call Isaac APIs.
        Physical housing prims remain attached to the original arm links.
        """
        if self.backend != "tiled": return
        import torch
        from isaaclab.utils.math import combine_frame_transforms
        camera = self.tiled_camera
        if self.camera_indices is None:
            self.camera_indices = {str(p.GetPath()).split('/')[-2]: i
                                   for i,p in enumerate(camera._view.prims)}
            ordered=sorted(self.spec['streams'],key=self.camera_indices.get)
            rows=[self.spec['streams'][n] for n in ordered]
            self.local_optical=torch.tensor([r['parent_to_optical_wxyz'] for r in rows],
                device=self.scene.robot.device)
            self.optical_parent_ids=[self.scene.robot.body_names.index(r['parent_body'])
                if r['parent_body']!='world' else 0 for r in rows]
            self.world_optical_ids=[i for i,r in enumerate(rows) if r['parent_body']=='world']
        parents=self.scene.robot.data.body_link_pose_w[0,self.optical_parent_ids,:7].clone()
        for i in self.world_optical_ids:
            parents[i]=torch.tensor([0.,0.,0.,1.,0.,0.,0.],device=parents.device)
        pos,quat=combine_frame_transforms(parents[:,:3],parents[:,3:],
            self.local_optical[:,:3],self.local_optical[:,3:])
        poses=torch.cat((pos,quat),dim=-1)
        camera.set_world_poses(poses[:,:3],poses[:,3:],convention="ros")
        self.render_poses=poses

    def capture(self, *, step, sim_time, reset_id):
        import numpy as np
        import cv2
        import torch
        from isaaclab.utils.math import combine_frame_transforms
        frames, info = {}, {}
        diagnostic_due = step-self.last_diagnostic_step >= self.diagnostics_period
        if diagnostic_due: self.last_diagnostic_step = step
        if self.backend == "tiled":
            started=time.perf_counter()
            self.tiled_camera.update(1/30,force_recompute=True)
            if hasattr(self,"perf"):self.perf.add("camera_tiled_readback",time.perf_counter()-started)
        for name,camera in self.cameras.items():
            index=self.camera_indices[name]
            readback_started = time.perf_counter()
            if self.backend != "tiled": camera.update(1/30, force_recompute=True)
            # Keep the GPU readback contiguous RGBA; SIMD conversion returns
            # an owned RGB array without slow strided Torch/NumPy copies.
            rgba = camera.data.output["rgba"][index].cpu().numpy()
            rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
            depth = (camera.data.output["distance_to_image_plane"][index,:,:,0].cpu().numpy().copy()
                     if self.mode == "rgbd" else None)
            if hasattr(self, "perf"): self.perf.add("camera_readback", time.perf_counter()-readback_started)
            row = self.spec["streams"][name]
            if depth is not None:
                near,far = row["depth_valid_range_m"]
                mask = np.isfinite(depth) & (depth >= near) & (depth <= far)
                depth[~mask] = 0.
            if self.backend=='tiled':
                pose=self.render_poses[index:index+1]
            else:
                pose = torch.tensor([row["parent_to_optical_wxyz"]], device=self.scene.robot.device)
                if row["parent_body"] != "world":
                    parent = self.scene.robot.data.body_link_pose_w[:,self.scene.robot.body_names.index(row["parent_body"])]
                    pos,quat = combine_frame_transforms(parent[:,:3],parent[:,3:7],pose[:,:3],pose[:,3:7])
                    pose = torch.cat((pos,quat),dim=-1)
            frames[name] = {"rgb": rgb}
            if depth is not None: frames[name].update(depth_m=depth, depth_valid=mask)
            info[name] = {"world_from_optical_wxyz":pose[0].cpu().tolist(),
                "K":camera.data.intrinsic_matrices[index].cpu().tolist(),
                "sensor_refresh_id":int(camera.frame[index]), "diagnostics_sampled": diagnostic_due}
            if depth is not None: info[name]["depth_valid_fraction"] = float(mask.mean())
            if diagnostic_due:
                rgb_std = float(rgb.std())
                info[name].update(rgb_std=rgb_std, rgb_crc32=format(zlib.crc32(rgb.tobytes()), '08x'))
                if rgb_std < 1 or rgb.shape != (480,848,3):
                    raise RuntimeError(f"invalid rendered RGB: {name}")
                self.statistics[name] = dict(info[name], diagnostic_completed_step=step)
            if diagnostic_due and name != "global":
                from isaaclab.utils.math import quat_apply_inverse
                names = self.scene.robot.body_names
                keys = [name[0]+"_"+finger+"_"+part for finger in ("thumb","index_finger","middle_finger","ring_finger","pinky")
                    for part in ("proximal","middle","distal","tip")]
                points = self.scene.robot.data.body_link_pose_w[0,[names.index(k) for k in keys],:3]
                optical_points = quat_apply_inverse(pose[:,3:].expand(len(keys),-1),points-pose[:,:3])
                xyz = optical_points.cpu().numpy()
                uv = xyz[:,:2]/xyz[:,2:]*row["render_K"][0]+np.array([424.,240.])
                info[name]["hand_keypoints_optical_m"] = dict(zip(keys,xyz.tolist()))
                info[name]["hand_keypoints_uv"] = dict(zip(keys,uv.tolist()))
                info[name]["all_20_keypoints_in_frame"] = bool(((uv[:,0]>=12)&(uv[:,0]<836)&(uv[:,1]>=12)&(uv[:,1]<468)&(xyz[:,2]>.07)).all())
                coverage = self.coverage.setdefault(name,{"tested_frames":0,"all_20_in_frame":0,
                    "min_border_margin_px":float("inf"),"min_keypoint_depth_m":float("inf")})
                coverage["tested_frames"] += 1
                coverage["all_20_in_frame"] += int(info[name]["all_20_keypoints_in_frame"])
                coverage["min_border_margin_px"] = min(coverage["min_border_margin_px"],
                    float(np.min(np.stack((uv[:,0],848-uv[:,0],uv[:,1],480-uv[:,1])))))
                coverage["min_keypoint_depth_m"] = min(coverage["min_keypoint_depth_m"],float(xyz[:,2].min()))
        # Sample expensive visibility diagnostics; every raw frame still has pose/K/time.
        if diagnostic_due:
            # Verify the global view at every rendered sample, rather than only
            # relying on a few screenshots. Projection is not an occlusion test.
            from isaaclab.utils.math import quat_apply, quat_apply_inverse
            g=info["global"]
            gp=torch.tensor(g["world_from_optical_wxyz"],device=self.scene.robot.device)
            keys=[side+"_"+finger+"_"+part for side in ("l","r")
                for finger in ("thumb","index_finger","middle_finger","ring_finger","pinky")
                for part in ("proximal","middle","distal","tip")]
            bodies=self.scene.robot.body_names
            groups={"hands_40":self.scene.robot.data.body_link_pose_w[0,[bodies.index(k) for k in keys],:3],
                "table_4":torch.tensor(self.table_corners,device=gp.device)}
            boxes=[]
            g['missing_diagnostic_objects'] = sorted(set(self.object_local_corners)-set(self.scene.objects))
            for name,local_points in self.object_local_corners.items():
                if name not in self.scene.objects:
                    continue
                obj=self.scene.objects[name].data.root_pose_w[0]
                local=torch.tensor(local_points,device=gp.device)
                boxes.append(quat_apply(obj[3:].expand(len(local),-1),local)+obj[:3])
            if boxes:
                groups["task_object_box_corners"]=torch.cat(boxes)
            g["frustum_groups"]={}
            for name,points in groups.items():
                xyz=quat_apply_inverse(gp[3:].expand(len(points),-1),points-gp[:3]).cpu().numpy()
                K=np.asarray(g["K"]);projected=xyz@K.T;uv=projected[:,:2]/projected[:,2:]
                margins=np.stack((uv[:,0],848-uv[:,0],uv[:,1],480-uv[:,1]))
                lo,hi=self.spec["streams"]["global"]["depth_valid_range_m"]
                in_frame=bool(np.isfinite(uv).all() and (margins>=12).all() and (xyz[:,2]>0).all())
                in_depth=bool(((xyz[:,2]>=lo)&(xyz[:,2]<=hi)).all())
                g["frustum_groups"][name]={"point_count":len(points),"all_in_frame":in_frame,
                    "all_in_depth_range":in_depth,"min_border_margin_px":float(margins.min()),
                    "depth_range_m":[float(xyz[:,2].min()),float(xyz[:,2].max())]}
                c=self.global_coverage.setdefault(name,{"tested_frames":0,"all_in_frame":0,"all_in_depth_range":0,
                    "min_border_margin_px":float("inf"),"min_depth_m":float("inf"),"max_depth_m":0.})
                c["tested_frames"]+=1;c["all_in_frame"]+=int(in_frame);c["all_in_depth_range"]+=int(in_depth)
                c["min_border_margin_px"]=min(c["min_border_margin_px"],float(margins.min()))
                c["min_depth_m"]=min(c["min_depth_m"],float(xyz[:,2].min()))
                c["max_depth_m"]=max(c["max_depth_m"],float(xyz[:,2].max()))
        now = time.monotonic()
        self.first_wall = now if self.first_wall is None else self.first_wall
        self.last_wall = now
        self.count += 1
        meta = {"sample_id":self.count, "completed_step":step, "simulation_time_s":sim_time,
            "wall_monotonic_s":now, "reset_id":reset_id, "cameras":info,
            "joint_positions_rad":self.scene.robot.data.joint_pos[0].tolist(),
            "joint_velocities_rad_s":self.scene.robot.data.joint_vel[0].tolist(),
            "frame_convention":"ROS_OPTICAL_X_RIGHT_Y_DOWN_Z_FORWARD; quaternion WXYZ",
            "modalities":self.spec["active_modalities"],
            "depth_semantics":("OPTICAL_Z_METERS; INVALID=0; IDEAL_NOT_REAL_STEREO" if self.mode=="rgbd" else "NOT_CAPTURED")}
        self.latest = {"frames":frames,"meta":meta}
        if self.preview and now-self.last_preview_wall >= 1/15:
            preview_started = time.perf_counter()
            self.preview.update(self.latest, self.summary())
            self.last_preview_wall = now
            if hasattr(self, "perf"): self.perf.add("camera_preview", time.perf_counter()-preview_started)
        if self.writer or (self.output and (self.record or self.count == 1 or step % 240 == 0)):
            self.save_sample()
        return self.latest

    def save_sample(self):
        writer = self.writer or self.snapshot_writer
        if writer:
            started = time.perf_counter()
            writer.submit(self.latest['frames'], self.latest['meta'])
            if hasattr(self, "perf"): self.perf.add("camera_enqueue", time.perf_counter()-started)

    def summary(self):
        return {"samples":self.count, "scheduled_hz_simulation_time":30,
            "mode":self.mode, "backend":self.backend, "diagnostics_hz_simulation":240/self.diagnostics_period,
            "snapshot_writer":self.snapshot_writer.summary() if self.snapshot_writer else None,
            "writer":self.writer.summary() if self.writer else None,
            "measured_hz_wall":(self.count-1)/(self.last_wall-self.first_wall) if self.count>1 else None,
            "record_every_frame":self.record,"snapshot_period_simulation_s":None if self.record else 1.,
            "last_camera_metrics":self.statistics,"hand_frustum_coverage":self.coverage,
            "global_frustum_coverage":self.global_coverage,
            "coverage_scope":"20 link origins including 5 fingertips; not surface visibility or occlusion certification"}

    def close(self):
        self.finish_recording()
        if self.output:
            (self.output/"cameras/rig.json").write_text(json.dumps(dict(self.spec,
                joint_names=self.scene.robot.joint_names,physics_rate_hz=240,units="meters_radians_seconds"),indent=2)+"\n")
        if self.snapshot_writer: self.snapshot_writer.finish()

    def finish_recording(self):
        return self.writer.finish() if self.writer else None

    def start_recording(self, root):
        """Start a new clip without restarting sensors or changing preview output."""
        from pathlib import Path
        from chopsticks_lab.dex_tasks.camera_writer import CameraArrayWriter
        if self.writer or self.record:
            raise RuntimeError('a camera recording is already active')
        root = Path(root)
        (root/'cameras').mkdir()
        self.writer = CameraArrayWriter(root/'cameras')
        self.record_root, self.record_start_count, self.record = root, self.count, True

    def stop_recording(self):
        if not self.writer:
            raise RuntimeError('no active camera recording')
        result = dict(self.finish_recording(), expected=self.count-self.record_start_count)
        (self.record_root/'cameras/rig.json').write_text(json.dumps(dict(self.spec,
            joint_names=self.scene.robot.joint_names, physics_rate_hz=240,
            units='meters_radians_seconds'), indent=2)+'\n')
        self.writer, self.record_root, self.record = None, None, False
        return result


class CameraPreview:
    STREAMS = ("global", "left_wrist", "right_wrist")
    SHORT_NAMES = {"all": "ALL", "global": "G", "left_wrist": "LW", "right_wrist": "RW"}
    ZOOM_STEPS = (.5, .75, 1., 1.25, 1.5, 2., 3.)
    GAP, LABEL_HEIGHT = 6, 20
    ASPECT = 848 / 480

    def __init__(self):
        import omni.ui as ui
        import omni.appwindow
        import omni.kit.app
        window_size=omni.appwindow.get_default_app_window().get_size()
        width=min(1110,max(420,window_size[0]/ui.Workspace.get_dpi_scale()-650))
        image_width=(width-12)/3
        image_height=image_width*480/848
        # Include title bar, status and stream labels so previews are not clipped
        # by the window frame on displays using a non-unit UI scale.
        self.window = ui.Window("RealSense | global + palm-side wrists | simulation", width=width,height=image_height+146,
            position_x=620,position_y=350, flags=ui.WINDOW_FLAGS_NO_SAVED_SETTINGS)
        self.providers = {name: ui.ByteImageProvider() for name in self.STREAMS}
        self.buffers, self.latest_rgb, self.images, self.cards, self.view_buttons = {}, {}, {}, {}, {}
        self.selected_streams, self.zoom = self.STREAMS, 1.
        self.fill_mode = 'fill'
        self._focus_return = None
        self._layout_size = None
        self.last_frame_status='Waiting for three RGB streams'
        self.last_update_wall=None
        with self.window.frame:
            with ui.VStack(spacing=4):
                self.label = ui.Label("Waiting for three RGB streams",height=32,word_wrap=True)
                with ui.HStack(height=26,spacing=4):
                    for name,short in self.SHORT_NAMES.items():
                        self.view_buttons[name] = ui.Button(short,width=42,
                            tooltip='Show all cameras' if name=='all' else 'Show / hide '+name,
                            clicked_fn=lambda n=name: self.toggle_stream(n))
                    ui.Spacer(width=6)
                    self.minus = ui.Button('-',width=28,clicked_fn=lambda: self.change_zoom(-1),tooltip='Zoom out')
                    self.zoom_label = ui.Label('100%',width=48,alignment=ui.Alignment.CENTER)
                    self.plus = ui.Button('+',width=28,clicked_fn=lambda: self.change_zoom(1),tooltip='Zoom in')
                    self.fill_button = ui.Button('FILL',width=44,clicked_fn=lambda: self.set_fill_mode('fill'),
                        tooltip='Stretch complete previews to fill width and height; recording unchanged')
                    self.fit_button = ui.Button('FIT',width=38,clicked_fn=lambda: self.set_fill_mode('fit'),
                        tooltip='Preserve original image proportions; empty space is possible')
                self.scroller = ui.ScrollingFrame(
                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                    vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                    style={'ScrollingFrame':{'scrollbar_size':12}})
                self.scroller.set_build_fn(self._build_images)
        self._update_controls()
        self.ui_update=omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._on_ui_update)

    def _build_images(self):
        import omni.ui as ui
        self.images, self.cards = {}, {}
        self._layout_size = None
        self.grid = ui.VGrid(width=0,height=0,column_count=len(self.selected_streams),spacing=self.GAP)
        with self.grid:
            for name in self.selected_streams:
                self.cards[name] = ui.VStack(width=240,height=156)
                with self.cards[name]:
                    ui.Label(self.SHORT_NAMES[name]+' | '+('D455' if name=='global' else 'D405'),height=20)
                    self.images[name] = ui.ImageWithProvider(self.providers[name],width=240,height=136,
                        fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT,
                        tooltip='Double-click: focus / restore camera selection',
                        mouse_double_clicked_fn=lambda x,y,button,mods,n=name:
                            self.toggle_focus(n) if button==0 else None)
        self._resize_images()

    def _update_controls(self):
        for name,button in self.view_buttons.items():
            selected = self.selected_streams==self.STREAMS if name=='all' else name in self.selected_streams
            button.style = {'Button':{'background_color':0xFF496C3C if selected else 0xFF373737}}
            if name!='all':
                button.tooltip = ('Keep at least one camera visible' if self.selected_streams==(name,)
                                  else ('Hide ' if selected else 'Show ')+name)
        self.zoom_label.text = f'{self.zoom:.0%}'
        for mode,button in (('fill',self.fill_button),('fit',self.fit_button)):
            button.style = {'Button':{'background_color':0xFF496C3C if self.fill_mode==mode else 0xFF373737}}
        self.minus.enabled = self.zoom>self.ZOOM_STEPS[0]
        self.plus.enabled = self.zoom<self.ZOOM_STEPS[-1]

    def _resize_images(self):
        import omni.ui as ui
        if not self.images:
            return
        # Reserve scrollbar space even in FIT so their appearance cannot cause
        # alternating layouts. Scale display widgets only, never camera arrays.
        width=max(1.,self.scroller.computed_width-16)
        height=max(1.,self.scroller.computed_height-16)
        count=len(self.images)
        # FIT keeps sensor proportions and chooses a grid. FILL is a separate
        # presentation mode: every selected view occupies its share of the full
        # window width AND height, so height changes never depend on an aspect
        # ratio breakpoint. Only the UI is stretched, not the camera arrays.
        def fit_width(columns):
            rows=math.ceil(count/columns)
            return max(1.,min((width-self.GAP*(columns-1))/columns,
                ((height-self.GAP*(rows-1))/rows-self.LABEL_HEIGHT)*self.ASPECT))
        if self.fill_mode=='fill':
            columns=count
            iw=max(1,math.floor((width-self.GAP*(count-1))/count*self.zoom))
            ih=max(1,math.floor((height-self.LABEL_HEIGHT)*self.zoom))
            policy=ui.IwpFillPolicy.IWP_STRETCH
        else:
            columns=max(range(1,count+1),key=lambda c:(fit_width(c),c))
            iw=max(1,math.floor(fit_width(columns)*self.zoom))
            ih=max(1,math.floor(iw/self.ASPECT))
            policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT
        rows=math.ceil(count/columns)
        if self._layout_size==(iw,ih,columns,count,self.fill_mode):
            return
        self.grid.column_count=columns
        self.grid.width=ui.Pixel(iw*columns+self.GAP*(columns-1))
        self.grid.height=ui.Pixel((ih+self.LABEL_HEIGHT)*rows+self.GAP*(rows-1))
        for name,widget in self.images.items():
            widget.fill_policy=policy
            widget.width,widget.height=ui.Pixel(iw),ui.Pixel(ih)
            self.cards[name].width,self.cards[name].height=ui.Pixel(iw),ui.Pixel(ih+self.LABEL_HEIGHT)
        self._layout_size=(iw,ih,columns,count,self.fill_mode)
        self._upload_preview()

    def set_fill_mode(self, mode):
        if mode not in ('fill','fit'):
            raise ValueError('unknown camera preview sizing mode')
        self.fill_mode=mode
        self.fit()

    def _set_streams(self, names):
        if not names or any(n not in self.STREAMS for n in names):
            raise ValueError('select one to three known cameras')
        self.selected_streams=tuple(n for n in self.STREAMS if n in names)
        self.fit()
        self.scroller.rebuild()
        self._upload_preview()

    def toggle_stream(self, name):
        if name not in self.SHORT_NAMES:
            raise ValueError('unknown camera preview stream')
        self._focus_return=None
        if name=='all':
            self._set_streams(self.STREAMS)
        elif name not in self.selected_streams:
            self._set_streams((*self.selected_streams,name))
        elif len(self.selected_streams)>1:
            self._set_streams(tuple(n for n in self.selected_streams if n!=name))

    def toggle_focus(self, name):
        if name not in self.selected_streams:
            return
        if len(self.selected_streams)>1:
            self._focus_return=self.selected_streams
            self._set_streams((name,))
        else:
            names=self._focus_return or self.STREAMS
            self._focus_return=None
            self._set_streams(names)

    def change_zoom(self, direction):
        index=self.ZOOM_STEPS.index(self.zoom)
        self.zoom=self.ZOOM_STEPS[max(0,min(len(self.ZOOM_STEPS)-1,index+direction))]
        self._update_controls()
        self._resize_images()
        self._upload_preview()

    def fit(self):
        self.zoom=1.
        self.scroller.scroll_x=self.scroller.scroll_y=0.
        self._update_controls()
        self._resize_images()

    def _upload_preview(self):
        import cv2
        import omni.ui as ui
        dpi=ui.Workspace.get_dpi_scale()
        small = (self._layout_size is not None and self._layout_size[0]*dpi<=424
                 and self._layout_size[1]*dpi<=240)
        for name in self.selected_streams:
            if name not in self.latest_rgb:
                continue
            rgb=self.latest_rgb[name]
            # Only use thumbnails when the displayed pixel width is small.
            # Large windows need native RGB pixels even with all three shown.
            if small:
                rgb=cv2.resize(rgb,(424,240),interpolation=cv2.INTER_AREA)
            rgba=cv2.cvtColor(rgb,cv2.COLOR_RGB2RGBA)
            self.buffers[name]=rgba
            self.providers[name].set_data_array(rgba.reshape(-1),[rgba.shape[1],rgba.shape[0]])

    def _on_ui_update(self, _event):
        import omni.timeline
        state='LIVE' if omni.timeline.get_timeline_interface().is_playing() else 'PAUSED'
        if state=='LIVE' and self.last_update_wall is not None and time.monotonic()-self.last_update_wall>2.:
            state='WAITING FOR FRAME'
        self.label.text=state+' | '+self.last_frame_status
        if self.window.visible:
            self._resize_images()

    def update(self,sample,summary):
        # Retain only the latest three RGB arrays for immediate view switching.
        # Do not crop/resize the samples passed to the separate recorder.
        self.latest_rgb={name:sample['frames'][name]['rgb'] for name in self.STREAMS}
        if self.window.visible:
            self._upload_preview()
        rate = summary["measured_hz_wall"]
        meta=sample['meta']
        self.last_update_wall=time.monotonic()
        self.last_frame_status = (f"{summary['mode'].upper()} frame {meta['sample_id']} | sim {meta['simulation_time_s']:.2f}s | "
            f"{rate or 0:.1f} samples/wall second | fixed global / wrists follow arms")
