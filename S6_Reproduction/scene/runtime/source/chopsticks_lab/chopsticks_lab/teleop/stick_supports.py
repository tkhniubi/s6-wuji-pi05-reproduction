"""Four static end supports; sticks remain separate free rigid bodies."""
from dataclasses import replace
import math


def supported_sticks(static, dynamic, metadata):
    table = next(s for s in static if s.path.endswith('/Table/Top'))
    top = table.translation[2]+table.size[2]/2
    supports=[]
    rods=[]
    records=[]
    for rod, lift in zip(dynamic, (.035,.055)):
        if rod.name not in ('chopstick_a','chopstick_b'):
            raise ValueError('expected only two sticks')
        rod=replace(rod, translation=(*rod.translation[:2],rod.translation[2]+lift))
        rods.append(rod)
        w,x,y,z=rod.orientation
        # Matrix columns for local x/y/z under the source rod quaternion.
        rx=(1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y))
        ry=(2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x))
        rz=(2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y))
        proximal,distal,length=rod.size
        yaw=math.atan2(rz[1],rz[0])
        for sign in (-1,1):
            station=sign*(length/2-.02)
            # Minimum underside over a 12mm long support: no initial penetration.
            bottoms=[]
            for axial in (station-.006,station+.006):
                diameter=distal+(proximal-distal)*(axial/length+.5)
                bottoms.append(rod.translation[2]+rz[2]*axial-abs(rx[2])*.75*diameter/2)
            support_top=min(bottoms)-.0001
            height=support_top-top
            if height <= 0:
                raise ValueError('support must be above table')
            path=table.path.rsplit('/Table/Top',1)[0]+f'/StickSupports/{rod.name}_{"tip" if sign<0 else "tail"}'
            center=(rod.translation[0]+rz[0]*station,rod.translation[1]+rz[1]*station,top+height/2)
            supports.append(replace(table,path=path,name=None,translation=center,
                size=(.012,.014,height),orientation=(math.cos(yaw/2),0.,0.,math.sin(yaw/2)),
                color=(.22,.42,.52)))
            records.append(dict(path=path,center_m=center,size_m=(.012,.014,height)))
    metadata=dict(metadata)
    metadata.update(initial_support='FOUR_STATIC_END_SUPPORTS_FREE_STICKS',
        fixture={'kind':'STAGGERED_END_SUPPORTS','supports':records,'lift_m':[.035,.055]},
        initial_stick_poses={r.name:[*r.translation,*r.orientation] for r in rods},
        initial_hull_bounds=None, rod_initial_center_z_env_m=None,
        support_height_difference_m=.02,
        source_table_clearance_metadata_superseded=True,
        task_acceptance='SUPPORT_LAYOUT_NOT_GRASP_VERIFIED')
    return tuple(static)+tuple(supports),tuple(rods),metadata
