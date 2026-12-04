"""30 Hz absolute right27 endpoints to constrained 240 Hz joint drives."""
import numpy as np

from .contract import indices
from ..dual_teleop.wrist_limits import WristEnvelope
from ..dual_teleop.constrained_ik import wrist_segment_allowed

class EndpointExecutor:
    def __init__(self,native_names,limits_canonical,initial_targets,*,arm_speed=2.,arm_acceleration=10.,hand_speed=1.2):
        self.order=indices(native_names)
        self.right=self.order[27:]
        self.left=self.order[:27]
        self.limits=np.asarray(limits_canonical,np.float64)
        if self.limits.shape!=(54,2) or not np.isfinite(self.limits).all() or np.any(self.limits[:,0]>self.limits[:,1]):
            raise ValueError('Invalid canonical joint limits')
        self.arm_speed=float(arm_speed)
        self.arm_acceleration=float(arm_acceleration)
        self.hand_speed=float(hand_speed)
        if min(self.arm_speed,self.arm_acceleration,self.hand_speed)<=0:raise ValueError('Invalid execution limits')
        self.envelope=WristEnvelope()
        self.reset(initial_targets)

    def reset(self,targets,velocity=None):
        self.command=np.asarray(targets,np.float64).copy()
        if self.command.shape!=(54,) or not np.isfinite(self.command).all(): raise ValueError('Invalid reset target')
        ordered=self.command[self.order]
        if np.any(ordered<self.limits[:,0]-1e-6) or np.any(ordered>self.limits[:,1]+1e-6):
            raise ValueError('Reset target outside joint limits')
        if not self.envelope.allows('right',ordered[32:34]):raise ValueError('Reset wrist outside CAD envelope')
        self.left_hold=self.command[self.left].copy()
        self.velocity=np.zeros(7) if velocity is None else np.asarray(velocity,np.float64)[self.right[:7]].copy()
        self.stats=dict(intervals=0,position_clipped=0,speed_clipped=0,acceleration_clipped=0,
                        wrist_clipped=0,wrist_routed=0,acceleration_relaxed_for_position_or_wrist=0,max_endpoint_change_rad=0.)

    def hold(self):
        self.velocity[:]=0.
        return self.command.astype(np.float32).copy(),np.zeros(54,np.float32)

    def _wrist_path(self,start,end):
        # A valid pair of endpoints can straddle a concave CAD boundary. A
        # straight chord may leave the envelope even when the original 240Hz
        # motion went around its knot. Explicitly include every crossed knot.
        end=np.asarray(end,np.float32).astype(np.float64)
        # Use one absolute float32 tolerance for saved starts and final targets.
        # A 1.1e-7 rad roundoff must not make even a hold action infeasible.
        if not self.envelope.allows('right',end,tolerance=1e-6):return None
        points=[np.asarray(start,float)]
        if abs(end[0]-start[0])>1e-12:
            knots=[x for x in self.envelope.axes['right'] if min(start[0],end[0])<x<max(start[0],end[0])]
            for x in sorted(knots,reverse=bool(end[0]<start[0])):
                fraction=(x-start[0])/(end[0]-start[0])
                y=start[1]+fraction*(end[1]-start[1])
                low,high=self.envelope.bounds('right',x)
                points.append(np.array([x,np.clip(y,low+2e-7,high-2e-7)]))
        points.append(np.asarray(end,float))
        if any(not wrist_segment_allowed(self.envelope,'right',a,b,tolerance=1e-6)
               for a,b in zip(points,points[1:])):return None
        distance=np.array([np.max(np.abs(b-a)) for a,b in zip(points,points[1:])])
        counts=np.maximum(1,np.ceil(distance/(self.arm_speed/240)-1e-8).astype(int))
        if counts.sum()>8:return None
        ideal=8*distance/max(float(distance.sum()),1e-12)
        for _ in range(8-int(counts.sum())):counts[int(np.argmax(ideal-counts))]+=1
        samples=[]
        for a,b,count in zip(points,points[1:],counts):
            samples.extend(a+(j/int(count))*(b-a) for j in range(1,int(count)+1))
        samples=np.asarray(samples,np.float32).astype(np.float64)
        for a,b in zip([start,*samples[:-1]],samples):
            if not wrist_segment_allowed(self.envelope,'right',a,b,tolerance=1e-6):return None
            if np.max(np.abs(b-a))>self.arm_speed/240+2e-7:return None
        return samples

    def expand(self,goal):
        goal=np.asarray(goal,np.float64)
        if goal.shape!=(27,) or not np.isfinite(goal).all():raise ValueError('Invalid right27 endpoint')
        self.stats['intervals']+=1
        previous=self.command[self.right].copy()
        limited=np.clip(goal,self.limits[27:,0],self.limits[27:,1])
        self.stats['position_clipped']+=int(np.max(np.abs(limited-goal))>1e-7)
        desired_velocity=(limited[:7]-previous[:7])*30.
        speed_velocity=np.clip(desired_velocity,-self.arm_speed,self.arm_speed)
        self.stats['speed_clipped']+=int(np.max(np.abs(desired_velocity-speed_velocity))>1e-6)
        velocity=np.clip(speed_velocity,self.velocity-self.arm_acceleration/30,self.velocity+self.arm_acceleration/30)
        self.stats['acceleration_clipped']+=int(np.max(np.abs(velocity-speed_velocity))>1e-6)
        endpoint=limited.copy()
        endpoint[:7]=np.clip(previous[:7]+velocity/30,self.limits[27:34,0],self.limits[27:34,1])
        endpoint[7:]=previous[7:]+np.clip(limited[7:]-previous[7:],-self.hand_speed/30,self.hand_speed/30)
        wrist_samples=None
        if not wrist_segment_allowed(self.envelope,'right',previous[5:7],endpoint[5:7],tolerance=1e-7):
            wrist_samples=self._wrist_path(previous[5:7],endpoint[5:7])
            if wrist_samples is not None:
                self.stats['wrist_routed']+=1
            else:
                lo,hi=0.,1.
                for _ in range(32):
                    alpha=(lo+hi)/2
                    pair=previous[5:7]+alpha*(endpoint[5:7]-previous[5:7])
                    if self._wrist_path(previous[5:7],pair) is not None:lo=alpha
                    else:hi=alpha
                endpoint[:7]=previous[:7]+lo*(endpoint[:7]-previous[:7])
                wrist_samples=self._wrist_path(previous[5:7],endpoint[5:7])
                if wrist_samples is None:raise ValueError('No feasible bounded wrist path')
                self.stats['wrist_clipped']+=1
        actual_velocity=(endpoint[:7]-previous[:7])*30.
        self.stats['acceleration_relaxed_for_position_or_wrist']+=int(np.max(np.abs(actual_velocity-self.velocity))>self.arm_acceleration/30+1e-6)
        anchor=self.command.copy()
        out,ff=[],[]
        prev32=anchor.astype(np.float32)
        for j in range(1,9):
            command=anchor.copy()
            command[self.right]=previous+(j/8)*(endpoint-previous)
            if wrist_samples is not None:command[self.right[5:7]]=wrist_samples[j-1]
            command[self.left]=self.left_hold
            command=command.astype(np.float32)
            velocity54=np.zeros(54,np.float32)
            velocity54[self.right[:7]]=(command[self.right[:7]]-prev32[self.right[:7]])*240.
            if not wrist_segment_allowed(self.envelope,'right',prev32[self.right[5:7]],command[self.right[5:7]],tolerance=1e-6):
                raise ValueError('Float32 wrist segment violates envelope')
            out.append(command);ff.append(velocity54)
            prev32=command
        self.command=out[-1].astype(np.float64)
        self.velocity=actual_velocity
        self.stats['max_endpoint_change_rad']=max(self.stats['max_endpoint_change_rad'],float(np.max(np.abs(endpoint-goal))))
        return np.stack(out),np.stack(ff)
