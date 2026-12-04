"""Passive measured-state acceptance. Does not claim task or path success."""
import math


class TaskMonitor:
    def __init__(self, scene):
        self.scene=scene;self.task=scene.metadata['task'];self.samples=[]
        import itertools
        import numpy as np
        import torch
        self.local_points={}
        for b in self.task['bodies']:
            points=[]
            for s in b['shapes']:
                if s['shape']=='mesh':
                    data=np.load(s['mesh_file'],allow_pickle=False);v=data['vertices']*s.get('mesh_scale',1.)
                elif s['shape']=='box':
                    v=np.array(list(itertools.product(*[(-a/2,a/2) for a in s['size']])))
                elif s['shape']=='sphere':
                    # Exact cardinal extrema; ball bounds are rotation invariant.
                    v=np.concatenate((np.eye(3),-np.eye(3)))*s['radius']
                else:
                    a=np.linspace(0,2*np.pi,96,endpoint=False)
                    v=np.array([(s['radius']*np.cos(t),s['radius']*np.sin(t),z)
                        for z in (-s['height']/2,s['height']/2) for t in a])
                    if s['axis']=='X':v=v[:,[2,0,1]]
                    elif s['axis']=='Y':v=v[:,[0,2,1]]
                points.append(v+np.asarray(s['position']))
            self.local_points[b['name']]=torch.tensor(np.concatenate(points),device=scene.robot.device,dtype=torch.float32)

    def sample(self, t):
        import torch
        from isaaclab.utils.math import quat_apply
        rows={}
        for name,obj in self.scene.objects.items():
            state=obj.data.root_state_w[0]
            corners=self.local_points[name]
            world=quat_apply(state[3:7].expand(len(corners),-1),corners)+state[:3]
            body=next(b for b in self.task['bodies'] if b['name']==name)
            if len(body['shapes'])==1 and body['shapes'][0]['shape']=='sphere':
                s=body['shapes'][0]
                center=quat_apply(state[3:7],torch.tensor(s['position'],device=state.device))+state[:3]
                world=torch.stack((center-s['radius'],center+s['radius']))
            rows[name]=dict(pose_wxyz=state[:7].tolist(),velocity=state[7:].tolist(),
                bounds_min_m=world.amin(0).tolist(),bounds_max_m=world.amax(0).tolist(),
                finite=bool(torch.isfinite(state).all()),
                linear_speed_m_s=float(torch.linalg.vector_norm(state[7:10])),
                angular_speed_rad_s=float(torch.linalg.vector_norm(state[10:13])))
        self.samples.append(dict(time_s=t,objects=rows))

    def report(self, contacts):
        rows=[(n,r) for sample in self.samples for n,r in sample['objects'].items()]
        last=self.samples[-1]['objects'] if self.samples else {}
        contacts={k:v for k,v in contacts.items() if '/DexTask/' in k}
        robot_contacts={k:v for k,v in contacts.items() if '/Tianji/' in k and v['max_impulse_ns']>1e-5}
        criteria=dict(samples_present=bool(rows),
            all_finite=bool(rows) and all(r['finite'] for _,r in rows),
            table_clearance_above_minus_1mm=bool(rows) and all(r['bounds_min_m'][2]>=self.task['parameters']['table_top_z_m']-.001 for _,r in rows),
            all_objects_on_table_xy=bool(rows) and all(r['bounds_min_m'][0]>=-.95 and r['bounds_max_m'][0]<=.25
                and r['bounds_min_m'][1]>=.25 and r['bounds_max_m'][1]<=1.05 for _,r in rows),
            final_linear_speed_below_2cm_s=bool(last) and all(r['linear_speed_m_s']<.02 for r in last.values()),
            final_angular_speed_below_0_2_rad_s=bool(last) and all(r['angular_speed_rad_s']<.2 for r in last.values()),
            contact_penetration_above_minus_1mm=all(v['min_separation_m']>=-.001 for v in contacts.values()),
            no_initial_robot_tool_contact=not robot_contacts)
        return dict(schema='dex_scene_audit.v1',task_id=self.task['task_id'],
            status='PASS' if all(criteria.values()) else 'FAIL',criteria=criteria,
            initial=self.samples[0] if self.samples else None,final=self.samples[-1] if self.samples else None,
            contacts=contacts,dimensions=self.task['dimensions'],limitations=self.task['limitations'],
            task_execution='NOT_TESTED',reachability='SEE_SEPARATE_IK_REPORT',
            scope='INITIAL_LAYOUT_AND_PASSIVE_SETTLING_ONLY_NO_TELEOP_NO_GRASP_SUCCESS')
