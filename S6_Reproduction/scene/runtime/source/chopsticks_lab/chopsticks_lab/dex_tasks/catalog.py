"""Metric task geometry, shared by USD construction and offline audits.

All dimensions are meters. Imported mechanism CAD and parametric tools use
auditable collision geometry. No tool is attached to a robot or animated by a script.
"""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = ROOT / "configs/scenes/dex_tasks"
TASK_IDS = ("s1_knob", "s2_plunger", "s3_tongs", "s4_reorient", "s5_thumb_lid",
            "s6_sorting", "b1_bottle_cap", "b2_box", "b3_assembly", "b4_handover", "b5_marker_cap", "b6_scissors_card")
BLUE, ORANGE, GREY, GREEN = (.13, .43, .72), (.94, .42, .12), (.32, .36, .40), (.17, .66, .40)
TABLE_Z = .74
LAYOUT_VERSION = 'ergonomic_v4'


def mesh_asset(name,color=BLUE):
    path=ROOT/'assets/generated/dex_tasks/meshes'/f'{name}.json'
    data=json.loads(path.read_text())
    return dict(shape='mesh',mesh_file=str(ROOT/data['path']),bounds=data['bounds'],
        source=data['source'],sha256=data['sha256'],position=[0.,0.,0.],color=list(color),
        convex=bool(data.get('convex',False)))


def box(size, pos=(0., 0., 0.), color=BLUE):
    return dict(shape="box", size=list(size), position=list(pos), color=list(color))


def cylinder(radius, height, pos=(0., 0., 0.), color=BLUE, axis="Z"):
    return dict(shape="cylinder", radius=radius, height=height, axis=axis,
                position=list(pos), color=list(color))


def hollow_box(size, wall=.006, color=BLUE):
    x, y, z = size
    return [box((x,y,wall),(0,0,-z/2+wall/2),color),
            box((wall,y,z),(-x/2+wall/2,0,0),color), box((wall,y,z),(x/2-wall/2,0,0),color),
            box((x-2*wall,wall,z),(0,-y/2+wall/2,0),color),
            box((x-2*wall,wall,z),(0,y/2-wall/2,0),color)]


def sphere(radius, pos=(0., 0., 0.), color=BLUE):
    return dict(shape='sphere', radius=radius, position=list(pos), color=list(color))


def _body(name, position, shapes, mass=.08, fixed=False, quat=(1.,0.,0.,0.)):
    return dict(name=name, position=list(position), orientation=list(quat), mass_kg=mass,
                fixed=fixed, shapes=shapes)


def _joint(name, kind, a, b, anchor, axis, limits, damping=.01, spring=0., rest=0.):
    return dict(name=name, kind=kind, body0=a, body1=b, anchor_world=list(anchor), axis=axis,
                limits=list(limits), damping=damping, stiffness=spring, rest=rest,
                collision_between_joint_bodies=False)


def make_task(task_id, overrides=None):
    """Build an inspectable recipe; configs contain only validated task parameters."""
    if task_id not in TASK_IDS:
        raise ValueError(f"Unknown task {task_id!r}; choices: {TASK_IDS}")
    params = dict(center_xy=([-.10,.59] if task_id.startswith("s") else [-.35,.61]),
                  friction_static=.8, friction_dynamic=.6, restitution=0.,
                  clearance_m=.002, table_top_z_m=.94, scale=1., yaw_deg=0.,
                  loose_body_xy_m={}, loose_body_yaw_deg={}, excluded_bodies=[])
    if task_id=='b6_scissors_card':
        params['scissors_yaw_deg']=0.
    if overrides:
        unknown = set(overrides)-set(params)
        if unknown:
            raise ValueError(f"unknown task parameters: {unknown}")
        params.update(overrides)
    x,y = params["center_xy"]
    z = TABLE_Z + params["clearance_m"]
    bodies, joints, limits, dimensions = [], [], [], {}
    source = []
    extra = {}
    name = ""
    if task_id == "s1_knob":
        name = "单手：固定底座旋钮连续旋转"
        bodies = [_body("base",(x,y,z+.018),[box((.12,.10,.036),color=GREY)],.3,True),
                  _body("knob",(x,y,z+.067),[cylinder(.032,.032,color=BLUE),
                    box((.055,.012,.009),(0,0,.020),ORANGE)],.06)]
        joints = [_joint("knob_axis","revolute","base","knob",(x,y,z+.051),"Z",(-36000,36000),.002)]
        dimensions = dict(knob_diameter_mm=64, grip_height_mm=32)
        limits = ["固定底座；测试换指连续转动，不包含螺纹、轴向进给或拆卸。"]
        source = ["https://github.com/x-robotics-lab/dexscrew"]
    elif task_id == "s2_plunger":
        name = "单手：有支架的注射器式推杆"
        # Horizontal X-axis barrel; the open compound shell is not a solid plug.
        bodies = [_body("barrel",(x,y,z+.045),[
            box((.16,.065,.012),(0,0,-.039),GREY),
            box((.012,.05,.060),(-.05,0,0),GREY),
            box((.10,.008,.04),(0,-.019,0),BLUE),box((.10,.008,.04),(0,.019,0),BLUE),
            box((.10,.030,.008),(0,0,-.016),BLUE),box((.10,.030,.008),(0,0,.016),BLUE),
            box((.008,.065,.014),(.052,0,-.015),ORANGE)],.3,True),
            _body("plunger",(x+.075,y,z+.045),[box((.11,.018,.018),(-.03,0,0),GREEN),
                box((.012,.048,.042),(.030,0,0),ORANGE)],.04)]
        joints = [_joint("plunger_slide","prismatic","barrel","plunger",(x+.075,y,z+.045),"X",(-.04,0.),1.0)]
        dimensions = dict(barrel_length_mm=100, plunger_stroke_mm=40, thumb_pad_mm=[48,42])
        limits = ["桶体有可见固定支架；只有推杆运动，无流体、针头、注射剂量仿真。"]
        source = ["https://github.com/srl-ethz/pomdar_benchmark"]
    elif task_id == "s3_tongs":
        name = "单手：弹簧夹开合与夹取方块"
        # Two L-shaped jaws, separated initially; spring opens a Z-axis hinge.
        bodies = [_body("tongs_lower",(x-.045,y,z+.018),[
            box((.14,.012,.024),(.055,-.023,0),BLUE),
            box((.020,.055,.024),(-.005,0,0),BLUE),
            box((.024,.017,.032),(.118,-.021,.004),ORANGE)],.05),
            _body("tongs_upper",(x-.045,y,z+.018),[
            box((.14,.012,.024),(.055,.023,0),GREEN),
            box((.024,.017,.032),(.118,.021,.004),ORANGE)],.05),
            _body("block",(x+.13,y+.10,z+.014),[box((.028,.028,.028),color=ORANGE)],.025)]
        joints = [_joint("spring_hinge","revolute","tongs_lower","tongs_upper",(x-.06,y,z+.018),"Z",(-15,22),.001,.001,15)]
        dimensions = dict(handle_length_mm=140, handle_separation_mm=46, block_side_mm=28)
        limits = ["刚性夹臂和弹簧铰链；没有橡胶形变。需先拿起工具，未预绑定到手。"]
        source = ["https://github.com/brave-eai/dexjoco"]
    elif task_id == "s4_reorient":
        name = "单手：彩色立方体手内重定向"
        shapes=[box((.046,.046,.046),color=BLUE),
                box((.001,.030,.030),(.0236,0,0),ORANGE),
                box((.030,.001,.030),(0,.0236,0),GREEN)]
        bodies=[_body("cube",(x,y,z+.023),shapes,.06)]
        dimensions=dict(cube_side_mm=46)
        limits=["从桌面开始；换面和手内转动的成功尚需真人采集验证。色块也是微薄实体表面。"]
        source=["https://github.com/isaac-sim/IsaacLab"]
    elif task_id in ("s5_thumb_lid","b2_box"):
        single=task_id.startswith("s")
        name="单手：握盒并用拇指掀盖" if single else "双手：开盒、放块、合盖"
        sx,sy,sz=(.075,.06,.038) if single else (.15,.11,.05)
        base_z=z+sz/2
        lid_z=z+sz+.005
        bodies=[_body("box_base",(x,y,base_z),hollow_box((sx,sy,sz),.005),.10 if single else .18),
                _body("lid",(x,y,lid_z),[box((sx,sy,.008),color=GREEN),
                    box((.03,.016,.008),(0,sy/2+.006,0),ORANGE)],.03 if single else .06)]
        joints=[_joint("lid_hinge","revolute","box_base","lid",(x,y-sy/2,lid_z),"X",(0,120),.003)]
        if not single:
            bodies.append(_body("insert_block",(x+.15,y+.025,z+.014),[box((.028,.028,.028),color=ORANGE)],.025))
        dimensions=dict(box_outer_mm=[1000*sx,1000*sy,1000*sz], hinge_range_deg=[0,120], wall_mm=5)
        limits=["空心盒采用五块碰撞体；铰链盖可掀开，没有卡扣或密封圈。"]
        source=["https://github.com/MandiZhao/dexmachina","https://arxiv.org/abs/2506.11775"]
    elif task_id == "b1_bottle_cap":
        name="双手：持瓶与旋转瓶盖"
        bodies=[_body("bottle",(x,y,z+.070),[cylinder(.030,.14,color=BLUE)],.15),
                _body("cap",(x,y,z+.157),[cylinder(.034,.030,color=ORANGE),
                    box((.052,.010,.004),(0,0,.017),GREEN)],.04)]
        joints=[_joint("cap_rotation","revolute","bottle","cap",(x,y,z+.142),"Z",(-36000,36000),.005)]
        dimensions=dict(bottle_diameter_mm=60, bottle_height_mm=140, cap_diameter_mm=68)
        limits=["首版验收持瓶与旋盖相对转动；盖不脱离，无真实螺纹，不能算完整开瓶。"]
        source=["https://github.com/ToruOwO/twisting-lids"]
    elif task_id == "b3_assembly":
        name="双手：粗销、孔座与套环装配"
        # 34 mm square aperture, 28 mm peg: 3 mm radial clearance.
        sz=.05
        shapes=[box((.10,.10,.008),(0,0,-.021),BLUE),
                box((.033,.10,.042),(-.0335,0,.004),BLUE),box((.033,.10,.042),(.0335,0,.004),BLUE),
                box((.034,.033,.042),(0,-.0335,.004),BLUE),box((.034,.033,.042),(0,.0335,.004),BLUE)]
        # Open ring with 36 mm aperture. Rigid bodies remain independent.
        ring=[box((.014,.064,.014),(-.025,0,0),GREEN),box((.014,.064,.014),(.025,0,0),GREEN),
              box((.036,.014,.014),(0,-.025,0),GREEN),box((.036,.014,.014),(0,.025,0),GREEN)]
        bodies=[_body("socket",(x-.10,y,z+.025),shapes,.20),
                _body("peg",(x+.08,y,z+.016),[box((.09,.028,.028),color=ORANGE)],.04),
                _body("ring",(x+.01,y+.13,z+.007),ring,.03)]
        dimensions=dict(socket_aperture_mm=34, peg_section_mm=28, insertion_depth_mm=42, ring_aperture_mm=36)
        limits=["大间隙入门装配；无吸附、自动对齐或插入后焊接；不是精密压配。"]
        source=["https://github.com/NVlabs/dexmimicgen","https://github.com/brave-eai/dexjoco"]
    elif task_id == "b4_handover":
        name="双手：厚杆交接并换抓重定向"
        bodies=[_body("baton",(x,y,z+.018),[box((.18,.036,.036),color=BLUE),
                box((.035,.037,.037),(.06,0,0),ORANGE)],.09)]
        dimensions=dict(baton_size_mm=[180,36,36])
        limits=["刚性厚杆，无预抓持；要求接手后原手释放再重定向，不能以两手碰到物体代替成功。"]
        source=["https://github.com/LQTS/VTDexManip"]
    elif task_id == 's6_sorting':
        name='单手：红色方块与蓝色圆球入篮（含颜色/形状干扰物）'
        red,blue=(.72,.025,.035),(.025,.19,.80)
        bodies=[_body('basket',(-.38,.60,z+.0425),
                      hollow_box((.24,.18,.085),.007,(.82,.74,.59)),mass=.65,fixed=False)]
        items=[('red_cube',(-.16,.49),box((.055,)*3,color=red),.0275,.09),
               ('blue_sphere',(-.20,.59),sphere(.030,color=blue),.030,.075),
               ('blue_cube',(-.28,.44),box((.052,)*3,color=blue),.026,.08),
               ('red_sphere',(-.105,.69),sphere(.028,color=red),.028,.07),
               ('yellow_cylinder',(-.08,.82),cylinder(.026,.060,color=(.91,.58,.025)),.030,.075),
               ('green_cube',(-.55,.45),box((.050,)*3,color=(.035,.49,.19)),.025,.07),
               ('orange_cylinder',(.065,.78),cylinder(.026,.048,color=(.91,.23,.025)),.024,.065)]
        for item,xy,shape,h,m in items:
            body=_body(item,(*xy,z+h),[shape],m)
            body['role']='target' if item in ('red_cube','blue_sphere') else 'distractor'
            bodies.append(body)
        dimensions=dict(red_cube_side_mm=55,blue_sphere_diameter_mm=60,
                        basket_outer_mm=[240,180,85],basket_inner_mm=[226,166,78])
        limits=['篮筐为有底、四面实体围壁的开口容器；无吸附或自动搬运。',
                '篮筐为可移动刚体，可被接触推动或抓取；抓取分拣可用夹爪完成，不属于灵巧手独有能力。',
                '目标颜色和形状均需正确；其余保留物体是干扰物。']
        source=['LOCAL_METRIC_PARAMETRIC_SORTING_WORKCELL']
    else:
        name="双手：粗记号笔拔帽与回套"
        # Free rectangular cap: clearance 2 mm on each side, closed at +X.
        cap_shapes=[box((.055,.005,.030),(0,-.0175,0),GREEN),
                    box((.055,.005,.030),(0,.0175,0),GREEN),
                    box((.055,.030,.005),(0,0,-.0175),GREEN),
                    box((.055,.030,.005),(0,0,.0175),GREEN),
                    box((.005,.040,.040),(.030,0,0),ORANGE)]
        bodies=[_body("marker",(x-.020,y,z+.020),[box((.14,.026,.026),color=BLUE)],.05),
                _body("marker_cap",(x+.060,y,z+.020),cap_shapes,.025)]
        dimensions=dict(marker_section_mm=26, cap_aperture_mm=30, cap_length_mm=60, radial_clearance_mm=2)
        limits=["笔帽为独立空心刚体，可完全脱开；大间隙且无弹性卡扣，拔帽阻力不代表真实产品。"]
        source=["https://github.com/PKU-MARL/DexterousHands"]
    # V2 uses genuine inspected mechanism meshes where suitable. Retain the
    # validated coarse definitions above as the auditable initial design.
    if task_id=='s2_plunger':
        bodies=[_body('barrel',(x,y,z+.024),[mesh_asset('syringe_barrier',(.77,.81,.82)),
            box((.14,.075,.008),(.015,0,-.020),GREY),
            box((.012,.045,.014),(.015,0,-.010),GREY)],.30,True),
            _body('plunger',(x,y,z+.024),[mesh_asset('syringe_rod',(.055,.16,.19))],.025)]
        joints=[_joint('plunger_slide','prismatic','barrel','plunger',(x,y,z+.024),'X',(0,.045),1.0)]
        dimensions=dict(barrel_outer_diameter_mm=23,flange_span_mm=63,plunger_stroke_mm=45,thumb_pad_diameter_mm=23)
        limits=['POMDAR 原始 CAD，轴向转为水平并添加固定金属支架；无流体、针头或真实注射剂量。']
    elif task_id=='s3_tongs':
        name='单手：弹簧钳开合与夹取小销块'
        steel=(.46,.49,.51);rubber=(.08,.085,.09);red=(.40,.065,.035)
        bodies=[_body('tongs_lower',(x,y,z+.016),[mesh_asset('tongs_3_'+p,steel) for p in ('jaw','pivot','shaft')]+[mesh_asset('tongs_'+str(n),c)
            for n,c in ((4,steel),(11,steel),(6,rubber),(7,red))],.065),
            _body('tongs_upper',(x,y,z+.016),[mesh_asset('tongs_10_'+p,steel) for p in ('jaw','pivot','shaft')]+[mesh_asset('tongs_'+str(n),c)
            for n,c in ((15,rubber),(16,red))],.055),
            _body('target_pedestal',(x+.13,y+.11,z+.008),[box((.045,.045,.016),color=GREY)],.08,True),
            _body('block',(x+.13,y+.11,z+.020),[box((.008,.008,.008),color=ORANGE)],.003)]
        pivot=json.loads((ROOT/'assets/generated/dex_tasks/meshes/scissors_geometry.json').read_text())['tongs_pivot_m']
        joints=[_joint('spring_hinge','revolute','tongs_lower','tongs_upper',
            (x+pivot[0],y+pivot[1],z+.016+pivot[2]),'Z',(-20,0),.003,.001,-10)]
        joints[0].update(collision_between_joint_bodies=True,
                        filtered_shape_pairs=[[1,0],[1,1],[1,2],[0,1],[2,1],
                                              [3,0],[3,1],[3,2],[4,0],[4,1],[4,2]],
                        closed_angle_deg=0.,pivot_filter_scope='CENTRAL_PIVOT_AND_BOLTS_ONLY_JAWS_AND_HANDLES_COLLIDE')
        for b in bodies[:2]:b.update(ccd=True,contact_offset_m=.0003,solver_iterations=64)
        bodies[0]['render_meshes']=[mesh_asset('tongs_'+str(n),c) for n,c in ((3,steel),(4,steel),(11,steel),(6,rubber),(7,red))]
        bodies[1]['render_meshes']=[mesh_asset('tongs_'+str(n),c) for n,c in ((10,steel),(15,rubber),(16,red))]
        dimensions=dict(tool_length_mm=178,handle_span_mm=77,uniform_source_scale=.09,block_side_mm=8,visible_target_pedestal_height_mm=16)
        limits=['DexJoCo 的 tongs 网格实际为短钳口钳具；统一缩放至 178 mm 长，目标改为支座上的 8 mm 小块；不使用原先 28 mm 方块冒充可夹入。']
    elif task_id=='b1_bottle_cap':
        bodies[0]['shapes']=[mesh_asset('lab_bottle',(.26,.15,.055))]
    elif task_id=='b5_marker_cap':
        bodies[0]['shapes']=[mesh_asset('marker_body',(.82,.80,.71))]
        bodies[1]['shapes']=[mesh_asset('cap_wall_'+str(i),(.03,.04,.05)) for i in range(24)]
        bodies[1]['shapes'].append(cylinder(.019,.005,(.030,0,0),(.03,.04,.05),'X'))
        bodies[1]['render_mesh']=mesh_asset('marker_cap_visual')
        dimensions=dict(marker_diameter_mm=26,cap_inner_diameter_mm=30,cap_outer_diameter_mm=38,
            cap_length_mm=60,radial_clearance_mm=2)
        limits=['笔帽使用 24 个凸扇形实体保留空腔，独立于笔身，可完全拔出；无弹性卡扣或墨水。']
    elif task_id=='b6_scissors_card':
        if params['scale']!=1.:raise ValueError('scissors/card mechanics currently require scale=1')
        from .scissors_task import recipe
        result=recipe(x,y,z)
        bodies,joints,dimensions,limits,source=[result[k] for k in ('bodies','joints','dimensions','limitations','sources')]
        extra={k:result[k] for k in ('cutting','goal')}
        name='双手：右手剪刀、左手硬卡纸沿线裁剪'
    excluded = set(params['excluded_bodies'])
    removable = {b['name'] for b in bodies if b.get('role') == 'distractor'}
    if excluded - removable:
        raise ValueError('only independent distractors may be excluded')
    bodies = [b for b in bodies if b['name'] not in excluded]
    task=dict(schema="dex_task.v3",task_id=task_id,title=name,parameters=params,
        bodies=bodies,joints=joints,dimensions=dimensions,limitations=limits,sources=source,
        required_hands=["right"] if task_id.startswith("s") else ["left","right"],
        task_success="NOT_TESTED", hardware_output=False)
    task.update(extra)
    from .layout import apply_layout
    apply_layout(task)
    if task_id=='b6_scissors_card':
        from .scissors_task import orient_scissors
        orient_scissors(task)
    if task_id=='s3_tongs':
        task['limitations']=['DexJoCo 短钳口钳具；钳身、铰链、碰撞体与目标同步放大。目标仍须小于真实钳口，不代替徒手分拣场景。']
    if task_id=='s6_sorting':
        task['goal']=dict(target_objects=['red_cube','blue_sphere'],receptacle='basket',
            distractors=[b['name'] for b in bodies if b.get('role')=='distractor'],
            instruction='Pick up the red cube and the blue sphere with the right hand and put both into the basket. Leave the other objects on the table.',
            completion='Both targets fully inside the inner basket volume, released and settled; no distractors in basket.',
            automatic_success='NOT_IMPLEMENTED_OPERATOR_LABEL_REQUIRES_REVIEW')
    return task


def load_task(task_id):
    path=CONFIG_DIR/(task_id+".json")
    cfg=json.loads(path.read_text())
    if cfg.get("schema")!="dex_task_config.v1" or cfg.get("task_id")!=task_id:
        raise ValueError("task config identity/schema mismatch")
    task=make_task(task_id,cfg.get("parameters"))
    if 'baseline_id' in cfg:
        task['baseline_id'] = cfg['baseline_id']
    task["config_file"]=str(path)
    return task


def layout_signature(task):
    import hashlib
    value={k:task[k] for k in ('task_id','parameters','bodies','joints','layout_version')}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def local_bounds(body):
    """Conservative AABB; hollow cavities are never treated as solid geometry."""
    lo,hi=[float("inf")]*3,[-float("inf")]*3
    for s in body["shapes"]:
        if s['shape']=='mesh':
            for i in range(3):
                lo[i]=min(lo[i],s['position'][i]+s['bounds'][0][i]);hi[i]=max(hi[i],s['position'][i]+s['bounds'][1][i])
            continue
        if s["shape"]=="box": half=[v/2 for v in s["size"]]
        elif s['shape']=='sphere':half=[s['radius']]*3
        else:
            half=[s["radius"]]*3;half["XYZ".index(s["axis"])]=s["height"]/2
        for i in range(3):
            lo[i]=min(lo[i],s["position"][i]-half[i]);hi[i]=max(hi[i],s["position"][i]+half[i])
    return lo,hi


def world_bounds(body):
    """Conservative initial bounds including the authored rotation."""
    import itertools
    lo,hi=local_bounds(body);w,x,y,z=body['orientation']
    matrix=((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
            (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
            (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
    points=[[sum(row[i]*v[i] for i in range(3))+p for row,p in zip(matrix,body['position'])]
            for v in itertools.product(*zip(lo,hi))]
    return [min(v[i] for v in points) for i in range(3)],[max(v[i] for v in points) for i in range(3)]


def validate_recipe(task):
    names=[b["name"] for b in task["bodies"]]
    if len(set(names))!=len(names):raise ValueError("duplicate rigid body names")
    for b in task["bodies"]:
        if not 0<b["mass_kg"]<=2:raise ValueError("invalid task mass")
        if not 1<=b.get('solver_iterations',32)<=255:raise ValueError('invalid PhysX position iteration count')
        if not 0<=b.get('velocity_iterations',8)<=255:raise ValueError('invalid PhysX velocity iteration count')
        if any(n not in names or n==b['name'] for n in b.get('filtered_body_pairs',[])):
            raise ValueError('invalid filtered body neighbour')
        if not all(math.isfinite(v) for v in b["position"]+b["orientation"]):raise ValueError("nonfinite pose")
        lo,hi=world_bounds(b)
        if min(hi[i]-lo[i] for i in range(3))<b.get('minimum_thickness_m',.005)-1e-8:raise ValueError("tool too thin for reviewed collision settings")
        if lo[2]<task['parameters']['table_top_z_m']-1e-6:raise ValueError("initial table penetration")
        if not (-.91<lo[0]<hi[0]<.21):raise ValueError("outside table X")
        if not (.29<lo[1]<hi[1]<1.01):raise ValueError("outside table Y")
    for j in task["joints"]:
        if not {j["body0"],j["body1"]}<=set(names):raise ValueError("unknown joint body")
        if not j["limits"][0]<=0<=j["limits"][1]:raise ValueError("zero startup outside joint range")
    return True
