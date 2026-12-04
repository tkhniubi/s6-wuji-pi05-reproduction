"""Contact/closing-gated straight-seam cutting for a stiff segmented card.

This is an explicitly approximate fracture model. It does not move tools,
attach them to fingers, delete paper, or command any robot joint.
"""
import copy
import math
import numpy as np


def rotation(wxyz):
    w,x,y,z=wxyz
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def cutting_gate(*,closing,loaded_both,aligned,points,front_before,front_after,
                 plane_tolerance,edge_tolerance):
    """Pure swept-front gate, also used by the numerical negative controls."""
    points=np.asarray(points,dtype=float)
    if not (closing and loaded_both and aligned):return np.zeros(len(points),dtype=bool)
    a,b=np.asarray(front_before),np.asarray(front_after)
    d=b-a;length=float(d@d)
    if length<1e-14:return np.zeros(len(points),dtype=bool)
    t=np.clip(((points[:,:2]-a)@d)/length,0.,1.)
    distance=np.linalg.norm(points[:,:2]-(a+t[:,None]*d),axis=1)
    return (abs(points[:,2])<=plane_tolerance)&(distance<=edge_tolerance)


class ScissorsRuntime:
    def __init__(self,scene):
        self.scene=scene;self.cfg=scene.metadata['task']['cutting']
        self.front=np.asarray(self.cfg['blade_front_angle_x_y'])
        self.time=0.;self.contacts={};self.events=[];self.previous_angle=None
        self.coverage=np.zeros((len(self.cfg['seams']),self.cfg['coverage_samples_per_segment']),dtype=bool)
        self.energy=np.zeros(len(self.cfg['seams']))
        self.dwell=np.zeros(len(self.cfg['seams']),dtype=int)
        self.last_closing_time=-1.;self.physics_dt=1/240
        self.released=np.zeros(len(self.cfg['seams']),dtype=bool)
        self.tensor_views=None;self.contact_diagnostics={}

    def read_contacts(self):
        # PhysX's tensor contact view reports GPU contacts at the solver step;
        # event callbacks can be absent in an isolated headless fixture.
        if self.tensor_views is None:
            import omni.physics.tensors as tensors
            self.tensor_sim=tensors.create_simulation_view('torch')
            self.tensor_sim.set_subspace_roots('/')
            root='/World/Workcell/DexTask/'
            self.card_names=[b['name'] for b in self.scene.metadata['task']['bodies']
                             if b.get('role')=='cuttable_card']
            self.tensor_views={side:self.tensor_sim.create_rigid_contact_view(root+'scissors_'+side,
                filter_patterns=[root+n for n in self.card_names],max_contact_data_count=2048)
                for side in ('l','r')}
        step_contacts={}
        for side,view in self.tensor_views.items():
            force_matrix=view.get_contact_force_matrix(dt=1.)
            if float(force_matrix.abs().max())<self.cfg['minimum_contact_impulse_ns']:continue
            force,point,normal,separation,count,start=view.get_contact_data(dt=1.)
            force,point,separation,count,start=[x.detach().cpu().numpy() for x in (force,point,separation,count,start)]
            pose=self.pose('scissors_'+side);R=rotation(pose[3:])
            for k,name in enumerate(self.card_names):
                n=int(count[0,k]);first=int(start[0,k])
                if not n:continue
                sl=slice(first,first+n)
                local=(point[sl]-pose[:3])@R
                # Only forward blade contacts qualify, never a handle/tang.
                mask=(local[:,0]>.005)&(local[:,0]<.090)
                impulse=float(abs(force[sl].reshape(-1)[mask]).sum())
                if impulse<self.cfg['minimum_contact_impulse_ns']:continue
                i=int(name.rsplit('_',1)[1])
                if '_outer_' not in name:
                    # Sum this blade's loads on the two inner half-cells;
                    # the later half must not overwrite an earlier contact.
                    step_contacts[(i,side)]=step_contacts.get((i,side),0.)+impulse
                row=self.contact_diagnostics.setdefault(name+'_'+side,dict(peak_impulse_ns=0.,min_separation_m=0.,steps=0))
                row['peak_impulse_ns']=max(row['peak_impulse_ns'],impulse)
                row['min_separation_m']=min(row['min_separation_m'],float(separation[sl].reshape(-1)[mask].min()))
                row['steps']+=1
        self.contacts.update({key:(self.time,value) for key,value in step_contacts.items()})

    def pose(self,name):
        return self.scene.objects[name].data.root_state_w[0,:7].detach().cpu().numpy().astype(float)

    def angle(self):
        a,b=self.pose('scissors_l'),self.pose('scissors_r')
        rel=rotation(a[3:]).T@rotation(b[3:])
        return self.cfg['initial_open_angle_rad']-math.atan2(rel[1,0],rel[0,0])

    def loaded(self,i):
        # Each blade must have physically loaded the same or adjacent segment
        # in the preceding 3 physics steps. Proximity reports alone are rejected.
        return all(any(self.time-self.contacts.get((j,side),(-1.,0.))[0]<=3*self.physics_dt
                       for j in range(max(0,i-1),min(len(self.released),i+2))) for side in ('l','r'))

    def blade_forces(self,i):
        return [max((v[1]/self.physics_dt for (j,s),v in self.contacts.items()
                     if s==side and abs(i-j)<=1 and self.time-v[0]<=1.25*self.physics_dt),default=0.)
                for side in ('l','r')]

    def front_point(self,angle):
        return np.array([np.interp(angle,self.front[:,0],self.front[:,i]) for i in (1,2)])

    def before_step(self):
        import torch
        torque=self.cfg['cutting_torque_nm'] if self.time-self.last_closing_time<.05 and any(self.loaded(i) and not self.released[i] for i in range(len(self.released))) else 0.
        axis=rotation(self.pose('scissors_l')[3:])[:,2]
        for name,sign in [('scissors_l',1),('scissors_r',-1)]:
            obj=self.scene.objects[name]
            force=torch.zeros((1,1,3),device=obj.device)
            moment=torch.tensor((sign*torque*axis).reshape(1,1,3),device=obj.device,dtype=torch.float32)
            obj.permanent_wrench_composer.set_forces_and_torques(force,moment,is_global=True)

    def set_released(self,i,value):
        import isaaclab.sim as sim_utils
        from pxr import UsdPhysics,Sdf
        stage=sim_utils.get_current_stage();seam=self.cfg['seams'][i];root='/World/Workcell/DexTask/'
        joint=UsdPhysics.Joint(stage.GetPrimAtPath(root+'joints/'+seam['joint']))
        joint.CreateCollisionEnabledAttr(bool(value))
        joint.CreateJointEnabledAttr(not value)
        relation=UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(root+seam['left'])).GetFilteredPairsRel()
        target=Sdf.Path(root+seam['right'])
        if value:relation.RemoveTarget(target)
        elif target not in relation.GetTargets():relation.AddTarget(target)
        self.released[i]=value

    def after_step(self,dt):
        self.physics_dt=dt
        self.time+=dt
        # Tensor data ties each gate to the solver step, independent of GUI.
        self.read_contacts()
        current=self.angle();previous=self.previous_angle;self.previous_angle=current
        if previous is None:return
        if previous-current>self.cfg['minimum_closing_speed_rad_s']*dt:self.last_closing_time=self.time
        closing=0.<current<.52 and self.time-self.last_closing_time<.05 and current-previous<1e-5
        if not closing:self.dwell[:]=0;return
        pose=self.pose('scissors_l');rot=rotation(pose[3:])
        a,b=self.front_point(previous),self.front_point(current)
        for i,seam in enumerate(self.cfg['seams']):
            if self.released[i]:continue
            if not self.loaded(i):self.dwell[i]=0;continue
            l,r=self.pose(seam['left']),self.pose(seam['right']);rl,rr=rotation(l[3:]),rotation(r[3:])
            c=(l[:3]+rl@seam['left_edge_local']+r[:3]+rr@seam['right_edge_local'])/2
            direction=rl[:,1]+rr[:,1];direction/=max(np.linalg.norm(direction),1e-9)
            normal=rl[:,2]+rr[:,2];normal/=max(np.linalg.norm(normal),1e-9)
            # Paper plane must contain the blade cutting direction and axle;
            # lying flat on the outside blade face must not trigger cutting.
            aligned=abs(normal@rot[:,2])<.40 and abs(normal@rot[:,0])<.40
            offsets=np.linspace(-.004,.004,self.coverage.shape[1])
            points=((c+offsets[:,None]*direction)-pose[:3])@rot
            hit=cutting_gate(closing=True,loaded_both=True,aligned=aligned,points=points,
                front_before=a,front_after=b,plane_tolerance=self.cfg['plane_tolerance_m'],edge_tolerance=self.cfg['edge_tolerance_m'])
            # A rigid bonded cell cannot be traversed fully before fracture.
            # Break this finite-resolution brittle bond when the edge has
            # entered the cell and both blades sustain its critical load.
            front_distance=np.linalg.norm(points[:,:2]-b,axis=1)
            at_front=aligned and np.any((front_distance<=self.cfg['edge_tolerance_m']) &
                                        (abs(points[:,2])<=self.cfg['plane_tolerance_m']))
            if hit.any():
                self.coverage[i]|=hit
                self.energy[i]+=self.cfg['cutting_torque_nm']*max(0.,previous-current)
            force_ok=min(self.blade_forces(i))>=self.cfg['fracture_force_n']
            self.dwell[i]=self.dwell[i]+1 if at_front and force_ok else 0
            if self.dwell[i]>=self.cfg['fracture_dwell_steps']:
                self.set_released(i,True)
                self.events.append(dict(time_s=self.time,seam=i,resistance_work_j=float(self.energy[i]),
                    blade_forces_n=self.blade_forces(i),opening_rad=current,
                    spatial_resolution_m=seam['length_m']))

    def state(self):
        return dict(schema='segmented_card_state.v1',released=self.released.tolist(),
                    coverage=self.coverage.tolist(),energy_j=self.energy.tolist(),dwell_steps=self.dwell.tolist(),
                    events=copy.deepcopy(self.events),separated=bool(self.released.all()),
                    contact_diagnostics=copy.deepcopy(self.contact_diagnostics),
                    task_success='NOT_AUTOMATICALLY_ESTABLISHED_BY_SEAM_SEPARATION')

    def validate_restore(self,state):
        if not isinstance(state,dict) or state.get('schema')!='segmented_card_state.v1' or len(state.get('released',[]))!=len(self.released):
            raise ValueError('cutting topology snapshot mismatch')
        if any(type(v) is not bool for v in state['released']):raise ValueError('invalid cut topology flags')
        coverage=np.asarray(state.get('coverage'));energy=np.asarray(state.get('energy_j'))
        dwell=np.asarray(state.get('dwell_steps',np.zeros_like(self.dwell)))
        if coverage.shape!=self.coverage.shape or coverage.dtype!=np.bool_:raise ValueError('invalid cut coverage')
        if energy.shape!=self.energy.shape or not np.isfinite(energy).all() or (energy<0).any():raise ValueError('invalid cut resistance work')
        if dwell.shape!=self.dwell.shape or not np.isfinite(dwell).all() or (dwell<0).any():raise ValueError('invalid cut dwell')
        if not isinstance(state.get('events'),list):raise ValueError('invalid cut events')

    def restore(self,state):
        self.validate_restore(state)
        for i,value in enumerate(state['released']):self.set_released(i,bool(value))
        self.coverage[:]=state['coverage'];self.energy[:]=state['energy_j']
        self.dwell[:]=state.get('dwell_steps',0);self.last_closing_time=-1.
        self.events=copy.deepcopy(state['events']);self.contact_diagnostics=copy.deepcopy(state.get('contact_diagnostics',{}))
        self.contacts.clear();self.previous_angle=None

    def close(self):
        self.tensor_views=None
        if hasattr(self,'tensor_sim'):self.tensor_sim=None
