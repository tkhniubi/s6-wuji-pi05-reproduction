"""Explicit test fixture: gravity drop into basket, never a grasp demonstration."""


def release_targets(scene):
    basket=scene.objects['basket'].data.root_pose_w[0]
    for name,dx,r in [('red_cube',-.055,.0275),('blue_sphere',.055,.030)]:
        obj=scene.objects[name];state=obj.data.root_state_w.clone()
        state[0,:3]=basket[:3]
        state[0,0]+=dx;state[0,2]+=.0425+.05+r
        state[0,3:7]=state.new_tensor([1.,0.,0.,0.]);state[0,7:]=0.
        obj.write_root_state_to_sim(state);obj.reset()
    scene.metadata['diagnostic_fixture']='TARGETS_RELEASED_ABOVE_BASKET_FOR_COLLISION_TEST_NOT_ROBOT_PICK_AND_PLACE'


def report(scene, task_audit):
    center=scene.objects['basket'].data.root_pose_w[0,:3].tolist()
    lo=[center[0]-.113,center[1]-.083,center[2]-.0425+.007]
    hi=[center[0]+.113,center[1]+.083,center[2]+.0425]
    objects=task_audit.samples[-1]['objects'];result={}
    for name in ('red_cube','blue_sphere'):
        item=objects[name]
        result[name]=dict(fully_inside=all(item['bounds_min_m'][i]>=lo[i]-.001 and item['bounds_max_m'][i]<=hi[i]+.001 for i in range(3)),
                         settled=item['linear_speed_m_s']<.02 and item['angular_speed_rad_s']<.2)
    return dict(status='PASS' if all(all(v.values()) for v in result.values()) else 'FAIL',objects=result,
                scope='GRAVITY_DROP_CONTAINER_COLLISION_ONLY_NO_ROBOT_GRASP')
