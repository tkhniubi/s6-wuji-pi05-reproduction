"""Read-only surface/table diagnostics using measured PhysX body transforms."""
import re


class SurfaceTableMonitor:
    def __init__(self, scene):
        import numpy as np
        import torch
        from scipy.spatial import ConvexHull
        from pxr import UsdGeom, UsdPhysics
        import isaaclab.sim as sim_utils
        from .scene import dual_workcell_specs
        stage=sim_utils.get_current_stage();cache=UsdGeom.XformCache()
        static,_=dual_workcell_specs(scene.metadata.get('table_top_z_m'))
        table=next(s for s in static if s.path.endswith('/Table/Top'))
        self.lo=np.array(table.translation)-np.array(table.size)/2
        self.hi=np.array(table.translation)+np.array(table.size)/2
        self.scene=scene;self.groups=[];self.minimum={};self.frames=0;self.last={}
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):continue
            path=str(prim.GetPath())
            if not ('/visuals/' in path or '/collisions/' in path):continue
            body=prim.GetParent()
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
            if not body or body.GetName() not in scene.robot.body_names:continue
            name=body.GetName()
            if not (name.startswith(('l_','r_')) or re.fullmatch('Link[1-7]_[LR]',name)):continue
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
            if len(points)<4:continue
            points=np.unique(points,axis=0)
            points=points[ConvexHull(points).vertices]
            matrix=np.asarray(cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse())
            points=points@matrix[:3,:3]+matrix[3,:3]
            group=('hand' if name.startswith(('l_','r_')) else 'arm')+('_visual' if '/visuals/' in path else '_collision')
            self.groups.append((group,name,scene.robot.body_names.index(name),
                torch.tensor(points,dtype=torch.float32,device=scene.robot.device)))

    def sample(self, time_s):
        from isaaclab.utils.math import quat_apply
        pose=self.scene.robot.data.body_link_pose_w[0]
        current={}
        for group,name,index,local in self.groups:
            p=pose[index]
            world=quat_apply(p[3:].expand(len(local),-1),local)+p[:3]
            lo,hi=world.amin(0).cpu().numpy(),world.amax(0).cpu().numpy()
            if not ((hi[:2]>=self.lo[:2])&(lo[:2]<=self.hi[:2])).all():continue
            # Conservative bound over the entire mesh if its XY box meets the
            # table. Positive proves clearance; negative requires contact review.
            gap=float(lo[2]-self.hi[2])
            row={'gap_lower_bound_m':gap,'body':name,'time_s':time_s}
            if group not in current or gap<current[group]['gap_lower_bound_m']:current[group]=row
            if group not in self.minimum or gap<self.minimum[group]['gap_lower_bound_m']:self.minimum[group]=row
        self.last=current;self.frames+=1
        return current

    def summary(self):
        return {'sampled_frames':self.frames,'table_top_world_z_m':float(self.hi[2]),
            'minimum':self.minimum,'scope':'Convex hull vertices of each visible/collision mesh transformed by measured body poses; conservative lower Z bound over table XY. Not all-workspace certification.'}
