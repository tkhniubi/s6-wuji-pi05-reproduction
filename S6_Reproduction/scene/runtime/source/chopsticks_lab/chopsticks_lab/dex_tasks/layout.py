"""Whole-mechanism metric transforms, shared by collision, render and joints."""
import math


def rotate_z(point, yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return [c*point[0]-s*point[1],s*point[0]+c*point[1],point[2]]


def apply_layout(task, recipe_table_z=.74):
    p=task['parameters'];scale=float(p['scale']);yaw=math.radians(p['yaw_deg'])
    if not .8<=scale<=1.5 or not .74<=p['table_top_z_m']<=.94:
        raise ValueError('layout outside reviewed size/height range')
    x,y=p['center_xy'];old_z=recipe_table_z+p['clearance_m'];new_z=p['table_top_z_m']+p['clearance_m']
    def transform(v):
        v=rotate_z([scale*(v[0]-x),scale*(v[1]-y),scale*(v[2]-old_z)],yaw)
        return [v[0]+x,v[1]+y,v[2]+new_z]
    q=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    for b in task['bodies']:
        if b['orientation']!=[1.,0.,0.,0.]:raise ValueError('compose recipe rotation explicitly')
        b['position']=transform(b['position']);b['orientation']=q[:]
        b['mass_kg']*=scale**3
        for s in b['shapes']+b.get('render_meshes',[])+([b['render_mesh']] if 'render_mesh' in b else []):
            s['position']=[v*scale for v in s['position']]
            if s['shape']=='mesh':
                s['mesh_scale']=scale;s['bounds']=[[v*scale for v in a] for a in s['bounds']]
            elif s['shape']=='box':s['size']=[v*scale for v in s['size']]
            else:
                s['radius']*=scale
                if 'height' in s:s['height']*=scale
    for j in task['joints']:
        j['anchor_world']=transform(j['anchor_world']);j['orientation_world_wxyz']=q[:]
        if j['kind']=='prismatic':
            j['limits']=[v*scale for v in j['limits']];j['rest']*=scale
    def dimension(k,v):
        return [dimension(k,a) for a in v] if isinstance(v,list) else v*scale if k.endswith('_mm') else v
    task['dimensions']={k:dimension(k,v) for k,v in task['dimensions'].items()}
    if 'uniform_source_scale' in task['dimensions']:task['dimensions']['uniform_source_scale']*=scale
    task['layout_version']='ergonomic_v4'
    task['layout']=dict(table_top_z_m=p['table_top_z_m'],uniform_scale=scale,yaw_deg=p['yaw_deg'],
                        dimensions_apply_to_collision=True,home_joints_changed=False)
    # Loose pieces are beyond, not inside, the initial handle approach lane.
    offsets={'s3_tongs':{'target_pedestal':(.19,.16),'block':(.19,.16)},
             'b2_box':{'insert_block':(.20,-.10)},
             'b3_assembly':{'ring':(.0,-.14)}}
    for b in task['bodies']:
        if b['name'] in offsets.get(task['task_id'],{}):
            dx,dy=offsets[task['task_id']][b['name']];b['position'][:2]=[x+dx,y+dy]
    # Explicit world XY placements for independent props only. Moving one link
    # of a mechanism would leave its joint anchors behind and is rejected.
    placements=p.get('loose_body_xy_m',{})
    known={b['name'] for b in task['bodies']}
    linked={j[k] for j in task['joints'] for k in ('body0','body1')}
    if set(placements)-known or set(placements)&linked:
        raise ValueError('loose placements must name independent task bodies')
    for b in task['bodies']:
        if b['name'] in placements:
            xy=placements[b['name']]
            if len(xy)!=2 or not all(math.isfinite(v) for v in xy):
                raise ValueError('loose placement must contain two finite coordinates')
            b['position'][:2]=list(xy)
    rotations = p.get('loose_body_yaw_deg', {})
    if set(rotations)-known or set(rotations)&linked:
        raise ValueError('loose rotations must name independent task bodies')
    for b in task['bodies']:
        if b['name'] in rotations:
            angle = math.radians(rotations[b['name']])/2
            if not math.isfinite(angle):
                raise ValueError('loose rotation must be finite')
            b['orientation'] = [math.cos(angle), 0., 0., math.sin(angle)]
