"""ScissorBot blade CAD with passive grips and a segmented stiff card.

The card is a finite-width straight-seam approximation, not a general FEM cutter.
"""
import json
import math


def orient_scissors(task):
    """Turn the tool and its pickup cradle together; leave the card in place."""
    from .layout import rotate_z
    yaw=math.radians(float(task['parameters']['scissors_yaw_deg']))
    if not math.isfinite(yaw):
        raise ValueError('scissors yaw must be finite')
    joint=next(j for j in task['joints'] if j['name']=='scissors_hinge')
    pivot=joint['anchor_world']
    total_yaw=yaw+math.radians(task['parameters']['yaw_deg'])
    quat=[math.cos(total_yaw/2),0.,0.,math.sin(total_yaw/2)]
    for body in task['bodies']:
        if body['name'] in ('scissors_l','scissors_r') or body.get('role')=='scissors_pickup_stand':
            offset=rotate_z([a-b for a,b in zip(body['position'],pivot)],yaw)
            body['position']=[a+b for a,b in zip(pivot,offset)]
            body['orientation']=quat[:]
    joint['orientation_world_wxyz']=quat[:]
    task['layout']['scissors_yaw_deg']=task['parameters']['scissors_yaw_deg']


def recipe(x, y, z):
    from .catalog import ROOT, mesh_asset, box, _body, _joint
    geometry=json.loads((ROOT/'assets/generated/dex_tasks/meshes/scissors_geometry.json').read_text())
    steel=(.60,.63,.66)
    bodies=[];joints=[]
    sx,sy=x+.21,y-.04
    tool_z=z+.075
    for side in ('l','r'):
        suffix='_open' if side=='r' else ''
        shapes=[mesh_asset('scissors_blade_'+side+suffix,steel),
                mesh_asset('scissors_tang_'+side+suffix,steel)]
        color=(.06,.20,.30) if side=='l' else (.67,.19,.055)
        shapes += [mesh_asset(f'scissors_grip_{side}_{i:02d}'+suffix,color) for i in range(24)]
        for i,shape in enumerate(shapes):shape['friction']=[.3,.2] if i<2 else [.9,.7]
        body=_body('scissors_'+side,(sx,sy,tool_z),shapes,.045)
        body.update(ccd=True,speculative_ccd=True,contact_offset_m=.001,solver_iterations=255,velocity_iterations=4)
        bodies.append(body)
    hinge=_joint('scissors_hinge','revolute','scissors_l','scissors_r',
                 (sx,sy,tool_z),'Z',(-math.degrees(.52)+14.,14.),.002,0.,0.)
    hinge.update(collision_between_joint_bodies=True,max_force_nm=.08,
                 physical_open_angle_deg_at_zero=14.)
    joints.append(hinge)
    # Three stepped pads support the two tangs and the lower blade. The support
    # polygon surrounds the combined COM; neither finger hole contains a post.
    # Pad heights match the CAD's separate blade/tang planes, with a 0.4 mm
    # settling gap. The entire tool remains free to lift vertically.
    graphite=(.075,.09,.105);metal=(.35,.40,.44);rubber=(.025,.032,.038)
    stand_shapes=[box((.098,.082,.008),(-.003,.004,.002),graphite)]
    for px,py,underside in ((-.040,-.019,.0015),(-.033,.027,-.0075),(.025,-.004,-.00315)):
        top=.075+underside-.0004
        stand_shapes += [box((.010,.010,top-.009),(px,py,(top-.003+.006)/2),metal),
                         box((.012,.012,.003),(px,py,top-.0015),rubber)]
    stand=_body('scissors_rest_cradle',(sx,sy,z),stand_shapes,.25,True)
    stand.update(role='scissors_pickup_stand',contact_offset_m=.0005)
    for shape in stand_shapes:shape['friction']=[.9,.7]
    bodies.append(stand)
    # A narrow central pedestal leaves 26 mm of card overhang on each side.
    # Unlike the old edge rails, it leaves room underneath the left-hand pinch.
    # Neither paper nor tool is kinematic, magnetized, or attached to a stand.
    cx,cy=x-.21,y+.025
    card_z=z+.0725
    stand=_body('card_rest_pedestal',(cx,cy,z),[
        box((.036,.050,.008),(0,0,.002),graphite),
        box((.012,.020,.062),(0,0,.037),metal),
        box((.028,.040,.004),(0,0,.070),rubber)],.12,True)
    stand.update(role='card_pickup_stand',contact_offset_m=.0005)
    for shape in stand['shapes']:shape['friction']=[.7,.5]
    bodies.append(stand)
    pitch=.01;thickness=.0006;seams=[];segments=5
    for i in range(segments):
        py=cy-(segments-1)*pitch/2+i*pitch
        for side,sgn,column in [('left',-1,0),('right',1,0),('left_outer',-1,1),('right_outer',1,1)]:
            name=f'card_{side}_{i:02d}'
            offset=.01005+column*.0201
            body=_body(name,(cx+sgn*offset,py,card_z+thickness/2),
                [box((.02,.0099,thickness),color=(.88,.83,.68))],.0001)
            body['shapes'][0]['friction']=[.5,.35]
            body.update(role='cuttable_card',ccd=True,speculative_ccd=True,contact_offset_m=.001,
                        minimum_thickness_m=thickness,solver_iterations=255,angular_damping=.2,
                        velocity_iterations=4,max_depenetration_velocity_m_s=5.)
            if not column:
                # Cells sharing a corner belong to the same material patch.
                # Their finite rigid thickness can otherwise fight the bend
                # joints. Only same-half immediate neighbours are excluded;
                # the two severed halves and non-neighbouring cells collide.
                body['filtered_body_pairs']=[f'card_{side}_outer_{k:02d}'
                    for k in (i-1,i+1) if 0<=k<segments]
            bodies.append(body)
            if i:
                bend=_joint(f'card_bend_{side}_{i:02d}','revolute',f'card_{side}_{i-1:02d}',name,
                            (cx+sgn*offset,py-pitch/2,card_z+thickness/2),'X',(-70.,70.),.0001,.02,0.)
                bend.update(max_force_nm=.015)
                joints.append(bend)
            if column:
                # A held outer edge must not make the whole half-sheet
                # kinematic. This bend lets material peel around each blade.
                inner=side.removesuffix('_outer')
                bend=_joint(f'card_width_{inner}_{i:02d}','revolute',f'card_{inner}_{i:02d}',name,
                            (cx+sgn*.0201,py,card_z+thickness/2),'Y',(-85.,85.),.0001,.02,0.)
                bend.update(max_force_nm=.015)
                joints.append(bend)
        # Bond torque compliance allows local opening behind the cutting front.
        name=f'card_seam_{i:02d}'
        bond=_joint(name,'revolute',f'card_left_{i:02d}',f'card_right_{i:02d}',
                    (cx,py,card_z+thickness/2),'Y',(-70.,70.),.0001,.02,0.)
        bond.update(max_force_nm=.015,cuttable=True)
        joints.append(bond)
        seams.append(dict(joint=name,left=f'card_left_{i:02d}',right=f'card_right_{i:02d}',
                          left_edge_local=[.01005,0,0],right_edge_local=[-.01005,0,0],length_m=.01))
    cutting=dict(schema='segmented_stiff_card.v1',seams=seams,initial_open_angle_rad=math.radians(14),
        blade_front_angle_x_y=geometry['blade_front_angle_x_y'],
        plane_tolerance_m=.0015,edge_tolerance_m=.0025,minimum_contact_impulse_ns=2e-7,
        cutting_torque_nm=.008,fracture_force_n=.4,fracture_dwell_steps=3,
        minimum_closing_speed_rad_s=.01,
        resolution_m=.01,thickness_m=thickness,coverage_samples_per_segment=5,
        model='PASSIVE_CARD_STRIPS_WITH_CLOSING_FRONT_AND_BILATERAL_FORCE_GATED_BRITTLE_BONDS',
        limitation='Short 50 mm straight premarked seam only; long-card continuous feed failed penetration checks. Bending and cutting resistance are uncalibrated. No arbitrary curve or calibrated paper fracture.')
    return dict(bodies=bodies,joints=joints,
        dimensions=dict(tool_length_mm=177,blade_length_mm=87,grip_hole_mm=[38,32],
                        card_size_mm=[80.3,50,.6],card_total_mass_g=2.,opening_limit_deg=math.degrees(.52),
                        scissors_pivot_above_table_mm=77.,card_rest_top_above_table_mm=74.,
                        card_free_edge_overhang_mm=26.15),
        limitations=[cutting['limitation'],'ScissorBot blades reused with new project-designed finger loops and positive masses; not the original robot-mounted zero-mass model.'],
        sources=['https://github.com/jiangranlv/ScissorBot','https://github.com/srl-ethz/pomdar_benchmark','https://github.com/NVlabs/DiSECt'],
        cutting=cutting,
        goal=dict(instruction='Pick up the scissors with the right hand, hold the stiff card with the left hand, and cut along the marked straight seam.',
                  automatic_success='SEAM_SEPARATION_ONLY_NOT_COMPLETE_BIMANUAL_TASK_ACCEPTANCE'))
