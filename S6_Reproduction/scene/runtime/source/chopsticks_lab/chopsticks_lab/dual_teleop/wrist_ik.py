"""Local redundant-arm posture bias; hard wrist limits still apply afterwards.

The seven-axis arm has one null direction away from singularities. Use it to
increase wrist clearance before the hard limit is reached, without changing
the linearized TCP task. This is not a global collision-free planner.
"""
import math
import torch


def clearance_bias(jacobian, joints, envelope, side, max_step=.04, influence=math.radians(12)):
    result=torch.zeros_like(joints)
    q6,q7=joints[0,5:7].tolist()
    bounds=envelope.bounds(side,q6)
    if bounds is None or max_step<=0:return result
    lower,upper=bounds
    margin=min(q7-lower,upper-q7)
    if margin>=influence:return result
    # Piecewise boundary derivative, evaluated at the actual measured posture.
    eps=1e-4
    a=envelope.bounds(side,q6-eps);b=envelope.bounds(side,q6+eps)
    if a is None or b is None:return result
    gradient=torch.zeros_like(joints)
    if upper-q7<=q7-lower:
        gradient[0,5]=(b[1]-a[1])/(2*eps);gradient[0,6]=-1.
    else:
        gradient[0,5]=-(b[0]-a[0])/(2*eps);gradient[0,6]=1.
    # Full SVD retains the seventh right singular vector. Suppress this local
    # scheme near a singularity, where a separate task-priority solver is needed.
    _,values,vh=torch.linalg.svd(jacobian,full_matrices=True)
    if float(values[0,-1])<.02:return result
    null=vh[:,-1,:]
    projected=(gradient*null).sum(dim=-1,keepdim=True)*null
    norm=torch.linalg.vector_norm(projected,dim=-1,keepdim=True)
    if float(norm[0,0])<1e-5:return result
    strength=max(0.,min(1.,(influence-margin)/influence))
    return max_step*strength*projected/norm
