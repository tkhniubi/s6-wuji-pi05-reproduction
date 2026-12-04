"""Linked scissors aperture design; immutable assets and idle-only USD edits."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import itertools
import json
import math
import os
import shutil
import tempfile

PROFILE_ROOT = 'assets/generated/dex_tasks/scissors_profiles'
LIMITS = ((60., 100.), (36., 64.))  # final scene millimetres, not scale factors


def validate_size(length, width):
    values = [round(float(length), 2), round(float(width), 2)]
    if any(not math.isfinite(v) or not lo <= v <= hi
           for v, (lo, hi) in zip(values, LIMITS)) or values[1] > values[0]:
        raise ValueError('L: 60..100 mm; W: 36..64 mm; L >= W')
    return values


def require_idle(*, tp=False, recording=False, saving=False, replay=False, io=False):
    if any((tp, recording, saving, replay, io)):
        raise ValueError('AST requires TP / REC OFF and no SAVE / RPL / IO')


def profile_directory(root, relative):
    base = (Path(root) / PROFILE_ROOT).resolve()
    path = (Path(root) / relative).resolve()
    if path.parent != base or not path.name or Path(relative).is_absolute():
        raise ValueError('invalid scissors profile directory')
    return path


def prepare_profile(root, length, width, scale):
    """Build both loops once in a content-addressed directory; never overwrite old assets."""
    root = Path(root)
    length, width = validate_size(length, width)
    scale = float(scale)
    if not math.isfinite(scale) or not 1. <= scale <= 1.5:
        raise ValueError('invalid scissors scale')
    script = root / 'scripts/teleop/prepare_scissors_assets.py'
    base = root / 'assets/generated/dex_tasks/meshes/scissors_geometry.json'
    design = dict(schema='scissors_equal_aperture.v1', length_mm=length, width_mm=width,
                  scale=scale, wall_mm=8., depth_mm=10., bevel_mm=2.,
                  generator_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                  base_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    key = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:20]
    relative = PROFILE_ROOT + '/' + key
    dest = profile_directory(root, relative)
    if (dest / 'profile.json').exists():
        stored = json.loads((dest / 'profile.json').read_text())
        if stored['design'] != design:
            raise ValueError('asset profile hash collision')
        for name, digest in stored['files'].items():
            if hashlib.sha256((dest / name).read_bytes()).hexdigest() != digest:
                raise ValueError('cached scissors profile damaged: ' + name)
        return relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='draft_', dir=dest.parent))
    try:
        spec = importlib.util.spec_from_file_location('scissors_profile_generator', script)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.OUT = temp
        # Keep the ring's solid front at the same distance from the hinge.
        # Shift the paired centres symmetrically when width changes.
        cx = -.074 * 1.35 / scale - (length - 80.) / (2000. * scale)
        cy = .024 * 1.35 / scale + (width - 48.) / (2000. * scale)
        for side, sign in (('l', -1), ('r', 1)):
            module.GRIPS[side]['hole_diameters_m'] = [length / (1000.*scale), width / (1000.*scale)]
            module.GRIPS[side]['center_m'] = [cx, sign * cy, -sign * .0045*1.35/scale]
        module.GRIP_WALL = .008 / scale
        module.GRIP_DEPTH = .010 / scale
        module.GRIP_BEVEL = .002 / scale
        geometry = json.loads(base.read_text())
        geometry['grips'] = module.prepare_grips()
        geometry['grips']['design'] = design
        (temp / 'scissors_geometry.json').write_text(json.dumps(geometry, indent=2)+'\n')
        for path in temp.glob('*.json'):
            if path.name == 'scissors_geometry.json': continue
            metadata = json.loads(path.read_text())
            metadata['path'] = relative + '/' + Path(metadata['path']).name
            path.write_text(json.dumps(metadata, indent=2)+'\n')
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in temp.iterdir()}
        (temp / 'profile.json').write_text(json.dumps(dict(design=design, files=files), indent=2)+'\n')
        os.rename(temp, dest)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    return relative


def new_recipe(old, profile):
    from .catalog import make_task
    params = dict(old['parameters'], grip_profile=profile)
    new = make_task(old['task_id'], params)
    # Keep runtime paths/metadata that are authored by build_task.
    result = copy.deepcopy(old)
    result.update(new)
    result['baseline_id'] = 'scissors_equal_' + Path(profile).name
    from .catalog import local_bounds
    result['local_bounds_corners'] = {b['name']: [list(v) for v in itertools.product(*zip(*local_bounds(b)))]
                                     for b in result['bodies']}
    return result


def apply_geometry(stage, old, new):
    """Update existing shapes only; rigid body/joint paths and tensor views stay stable.

    Called with the timeline STOPPED and input/recording off. The caller MUST
    restart physics to rebind all tensor views before reading them again.
    """
    import numpy as np
    import trimesh
    from pxr import Gf, Sdf, UsdGeom
    from .visuals import rounded_box
    names = ('scissors_l', 'scissors_r', 'scissors_rest_cradle')
    previous = {b['name']: b for b in old['bodies']}
    next_bodies = {b['name']: b for b in new['bodies']}
    changes = []
    def mesh(path, data):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh):
            raise ValueError('missing live scissors mesh: ' + path)
        g = UsdGeom.Mesh(prim)
        points = np.asarray(data.vertices)
        changes.extend([(g.GetPointsAttr(), [Gf.Vec3f(*map(float, v)) for v in points]),
                        (g.GetFaceVertexCountsAttr(), [3]*len(data.faces)),
                        (g.GetFaceVertexIndicesAttr(), np.asarray(data.faces).reshape(-1).tolist()),
                        (g.CreateExtentAttr(), [Gf.Vec3f(*map(float, v)) for v in (points.min(0), points.max(0))])])
        if g.GetNormalsAttr().HasAuthoredValue():
            changes.append((g.GetNormalsAttr(), [Gf.Vec3f(*map(float, n)) for n in data.vertex_normals]))
    for name in names:
        b = next_bodies[name]
        if len(b['shapes']) != len(previous[name]['shapes']):
            raise ValueError('asset editing cannot change body topology')
        path = old['body_paths'][name]
        for i, shape in enumerate(b['shapes']):
            p = path + f'/shape_{i:02d}'
            if shape['shape'] == 'mesh':
                with np.load(shape['mesh_file'], allow_pickle=False) as d:
                    m = trimesh.Trimesh(d['vertices']*shape.get('mesh_scale', 1.), d['faces'], process=False)
                mesh(p, m)
            elif shape['shape'] == 'box':
                prim = stage.GetPrimAtPath(p)
                if not prim: raise ValueError('missing live stand: ' + p)
                changes.extend([(prim.GetAttribute('xformOp:scale'), Gf.Vec3f(*shape['size'])),
                                (prim.GetAttribute('xformOp:translate'), Gf.Vec3d(*shape['position']))])
                m = rounded_box(shape['size']);m.vertices += shape['position']
                mesh(path+f'/Render_{i:02d}', m)
        if 'grip_render' in b:
            shape = b['grip_render']
            with np.load(shape['mesh_file'], allow_pickle=False) as d:
                mesh(path+'/GripSurface', trimesh.Trimesh(d['vertices']*shape.get('mesh_scale',1.), d['faces'], process=False))
    if any(not attr for attr, _ in changes): raise ValueError('missing authored geometry attribute')
    saved = [(attr, attr.Get()) for attr, _ in changes]
    try:
        with Sdf.ChangeBlock():
            for attr, value in changes: attr.Set(value)
    except Exception:
        with Sdf.ChangeBlock():
            for attr, value in saved:
                attr.Clear() if value is None else attr.Set(value)
        raise


def save_profile(task, output):
    """Persist only the applied profile; record pre-save config in the session."""
    from ..dual_teleop.session import atomic_json
    profile = task['parameters'].get('grip_profile')
    if not profile: raise ValueError('APLY before SAVE')
    path = Path(task['config_file'])
    cfg = json.loads(path.read_text())
    if cfg['task_id'] != 'b6_scissors_card': raise ValueError('wrong task config')
    out = Path(output)/'asset_edits';out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    backup = out/('config_before_'+digest+'.json')
    if not backup.exists(): atomic_json(backup, cfg)
    cfg['parameters']['grip_profile'] = profile
    cfg['baseline_id'] = task['baseline_id']
    atomic_json(path, cfg)
    return str(path)


def collision_probe(scene):
    """Test-only rays against cooked PhysX shapes, after the edited scene has stepped."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from omni.physx import get_physx_scene_query_interface
    from .catalog import ROOT
    task = scene.metadata['task']
    directory = profile_directory(ROOT, task['parameters']['grip_profile'])
    spec = json.loads((directory/'scissors_geometry.json').read_text())['grips']
    scale = task['parameters']['scissors_scale']
    pose = scene.objects['scissors_l'].data.root_state_w[0,:7].detach().cpu().numpy()
    rotation = Rotation.from_quat([*pose[4:7], pose[3]])
    centre = np.array(spec['loops']['l']['center_m'])*scale
    rx = spec['loops']['l']['hole_diameters_m'][0]*scale/2
    wall,depth = spec['wall_m']*scale, spec['depth_m']*scale
    direction = tuple(map(float,rotation.apply([0,0,-1])))
    rows = {}
    for name,dx in (('solid_back_edge', -rx-wall/2), ('open_hole',0)):
        p=centre+np.array([dx,0,depth/2+.01])
        origin=tuple(map(float,pose[:3]+rotation.apply(p)))
        hit=get_physx_scene_query_interface().raycast_closest(origin,direction,float(depth+.02))
        rows[name]=dict(hit=bool(hit['hit']),collision=str(hit.get('collision','')))
    rows['pass']=rows['solid_back_edge']['hit'] and '/scissors_l/shape_' in rows['solid_back_edge']['collision'] and not rows['open_hole']['hit']
    return rows
