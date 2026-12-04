"""User-approved S6 acceptance: both target objects have entered the basket.

Object truth is used only by the evaluator, never as policy input.
The horizontal centers must be inside the basket; a center above its rim is
accepted only for a geometrically supported stack, not partial rim entry. Coordinates follow the
movable basket. This is a geometric outcome, not a grasp or release detector.
No speed, hold-duration or distractor condition changes the result.
"""
import numpy as np


def rotation(q):
    q=np.asarray(q,float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-8:
        raise ValueError('Invalid basket orientation')
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def task_result(tail,task):
    if not tail:
        return dict(status='NOT_EVALUATED',reason='No completed observation')
    states=tail[-1]
    basket=np.asarray(states['basket'],float)
    rb=rotation(basket[3:7])
    # Interior dimensions from the recorded S6 basket collider construction.
    lower=np.array([-.113,-.083,-.0355])
    upper=np.array([.113,.083,.0425])
    geometry={}
    for name,state_value in states.items():
        if name=='basket':continue
        state=np.asarray(state_value,float)
        center=(state[:3]-basket[:3])@rb
        if name=='blue_sphere':
            lo,hi=center-.03,center+.03
        else:
            corners=np.asarray(task.get('local_bounds_corners',{}).get(name,
                [[x,y,z] for x in (-.0275,.0275) for y in (-.0275,.0275) for z in (-.0275,.0275)]))
            transformed=(corners@rotation(state[3:7]).T+state[:3]-basket[:3])@rb
            lo,hi=transformed.min(0),transformed.max(0)
        geometry[name]=dict(center=center,lo=lo,hi=hi,state=state)
    detail={}
    for name in ('red_cube','blue_sphere'):
        g=geometry[name];center=g['center'];bottom=float(g['lo'][2]);supports=[]
        for other,h in geometry.items():
            if other==name:continue
            other_inside=(np.all(h['center'][:2]>=lower[:2]) and np.all(h['center'][:2]<=upper[:2])
                          and lower[2]<=h['center'][2]<=upper[2] and h['lo'][2]>=lower[2]-.005)
            overlap=np.all(np.minimum(g['hi'][:2],h['hi'][:2])-np.maximum(g['lo'][:2],h['lo'][:2])>0)
            if other_inside and overlap and abs(bottom-h['hi'][2])<=.005:supports.append(other)
        center_below=bool(center[2]<=upper[2])
        inside=bool(np.isfinite(center).all() and np.all(center[:2]>=lower[:2]) and
                    np.all(center[:2]<=upper[:2]) and bottom>=lower[2]-.005 and
                    bottom<=upper[2]-.005 and (center_below or supports))
        detail[name]=dict(inside=inside,center_in_basket_m=center.tolist(),bottom_in_basket_m=bottom,
                         center_below_rim=center_below,stack_support_objects=supports,
                         linear_velocity_world_m_s=g['state'][7:10].tolist())
    inside=all(row['inside'] for row in detail.values())
    return dict(status='PASS' if inside else 'FAIL',targets_inside=inside,final=detail,
                criterion='both_targets_inside_or_supported_stack.v3',
                scope='Both horizontal centers inside; centers below rim or geometrically supported by an in-basket object; no speed, duration or distractor restriction',
                interior_lower_m=lower.tolist(),interior_upper_m=upper.tolist())
