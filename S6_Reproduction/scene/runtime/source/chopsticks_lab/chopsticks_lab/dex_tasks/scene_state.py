"""Serializable simulator snapshots. Imported by the recorder after Isaac starts."""
import copy
import platform
import sys
from pathlib import Path

from .collection import digest


def capture_lights():
    import isaaclab.sim as sim_utils
    from pxr import UsdLux
    result = {}
    for prim in sim_utils.get_current_stage().Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        attrs = {}
        for key in ('inputs:intensity', 'inputs:color', 'inputs:exposure',
                    'inputs:enableColorTemperature', 'inputs:colorTemperature'):
            value = prim.GetAttribute(key).Get()
            if value is not None:
                attrs[key] = value if isinstance(value, (float, int, bool, str)) else list(value)
        result[str(prim.GetPath())] = attrs
    return result


def restore_lights(values):
    import isaaclab.sim as sim_utils
    from pxr import Gf
    stage = sim_utils.get_current_stage()
    for path, attrs in values.items():
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError('missing light: '+path)
        for key, value in attrs.items():
            prim.GetAttribute(key).Set(Gf.Vec3f(*value) if isinstance(value, list) else value)


def capture_state(scene, targets, *, step=None):
    import isaaclab.sim as sim_utils
    from pxr import UsdPhysics
    robot = scene.robot
    stage = sim_utils.get_current_stage()
    return dict(schema='dex_scene_state.v1', step=step, physics_dt=1/240,
        joints_native=list(robot.joint_names), q=robot.data.joint_pos[0].tolist(),
        dq=robot.data.joint_vel[0].tolist(), targets=targets[0].tolist(),
        robot_root=robot.data.root_state_w[0].tolist(),
        objects={n: obj.data.root_state_w[0].tolist() for n, obj in scene.objects.items()},
        kinematic={n: bool(UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(obj.cfg.prim_path))
                           .GetKinematicEnabledAttr().Get()) for n, obj in scene.objects.items()},
        lights=capture_lights(),
        task_runtime=scene.task_runtime.state() if getattr(scene,'task_runtime',None) else None,
        actuator_state='IMPLICIT_DRIVES_NO_EXPLICIT_FILTER_STATE',
        limitation='Physics contact caches are not serialized; compare physical replay within measured tolerances.')


def validate_state(value, joint_names, object_names):
    import math
    if value.get('schema') != 'dex_scene_state.v1' or value.get('physics_dt') != 1/240:
        raise ValueError('unsupported initial state schema/clock')
    if value['joints_native'] != list(joint_names) or set(value['objects']) != set(object_names):
        raise ValueError('initial state joint/object contract mismatch')
    for name in ('q', 'dq', 'targets'):
        row = value[name]
        if len(row) != len(joint_names) or not all(math.isfinite(v) for v in row):
            raise ValueError('invalid joint initial state')
    for row in [value['robot_root'], *value['objects'].values()]:
        if len(row) != 13 or not all(math.isfinite(v) for v in row):
            raise ValueError('invalid rigid body initial state')
        if abs(sum(v*v for v in row[3:7])-1) > 1e-4:
            raise ValueError('invalid state quaternion')
    if set(value['kinematic']) != set(object_names):
        raise ValueError('missing kinematic flags')
    return True


def restore_state(scene, value):
    import torch
    validate_state(value, scene.robot.joint_names, scene.objects)
    if getattr(scene,'task_runtime',None):scene.task_runtime.validate_restore(value.get('task_runtime'))
    robot = scene.robot
    tensor = lambda x: torch.tensor([x], dtype=robot.data.joint_pos.dtype, device=robot.device)
    robot.reset()
    robot.write_root_state_to_sim(tensor(value['robot_root']))
    robot.write_joint_state_to_sim(tensor(value['q']), tensor(value['dq']))
    robot.set_joint_position_target(tensor(value['targets']))
    robot.set_joint_velocity_target(torch.zeros_like(robot.data.joint_pos))
    robot.set_joint_effort_target(torch.zeros_like(robot.data.joint_pos))
    for name, state in value['objects'].items():
        obj = scene.objects[name]
        obj.reset()
        if value['kinematic'][name]:
            obj.write_root_pose_to_sim(tensor(state[:7]))
        else:
            obj.write_root_state_to_sim(tensor(state))
    restore_lights(value['lights'])
    if getattr(scene,'task_runtime',None):
        if value.get('task_runtime') is None:raise ValueError('missing cutting topology snapshot')
        scene.task_runtime.restore(value['task_runtime'])
    return tensor(value['targets'])


def state_errors(scene, value):
    return dict(joints_rad=max(abs(a-b) for a, b in zip(scene.robot.data.joint_pos[0].tolist(), value['q'])),
                velocity_rad_s=max(abs(a-b) for a, b in zip(scene.robot.data.joint_vel[0].tolist(), value['dq'])),
                objects_m=max(abs(a-b) for n, obj in scene.objects.items()
                              for a, b in zip(obj.data.root_state_w[0, :3].tolist(), value['objects'][n][:3])))


def compatibility_contract(scene, config, provenance):
    import carb.settings
    import importlib.metadata
    import torch
    from .recording import file_fingerprint
    root=Path(__file__).resolve().parents[4]
    versions = {}
    for name in ('isaacsim', 'isaaclab', 'torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not-packaged'
    value = dict(schema='dex_replay_contract.v1', task=copy.deepcopy(scene.metadata['task']),
                 config=copy.deepcopy(config), cameras=copy.deepcopy(scene.metadata['cameras']),
                 joints_native=list(scene.robot.joint_names),
                 versions=versions, kit_version=carb.settings.get_settings().get('/app/version'),
                 platform=platform.platform(), python=sys.version.split()[0],
                 gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                 construction_inputs=[file_fingerprint(root/p) for p in (
                     'configs/scenes/composite_preview_v0.json',
                     'configs/workcell/placeholder_geometry.json',
                     'configs/teleop/tianji_wrist_envelope.json',
                     'source/chopsticks_lab/chopsticks_lab/composite_config.py',
                     'source/chopsticks_lab/chopsticks_lab/teleop/asset_plan.py',
                     'source/chopsticks_lab/chopsticks_lab/teleop/sim_assets.py')],
                 layers=sorted(provenance['loaded_usd_layers'], key=lambda x: x['path']), builders=provenance['builder_files'],
                 physics=provenance['physics_scenes'])
    # Camera runtime counters are not part of this metadata; mount/K/config are.
    value['fingerprint'] = digest(value)
    return value
