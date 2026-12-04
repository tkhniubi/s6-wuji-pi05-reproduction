"""Pure NumPy S6 observation and absolute-joint-action contract."""
import hashlib
import io
import json

import numpy as np

IMAGE_KEYS = {'global':'observation/image','left_wrist':'observation/left_wrist_image','right_wrist':'observation/right_wrist_image'}
PROMPT = 'Pick up the red cube and the blue sphere with the right hand and put both into the basket. Leave the other objects on the table.'

def canonical_names():
    result=[]
    for side,letter in [('L','l'),('R','r')]:
        result.extend(f'Joint{i}_{side}' for i in range(1,8))
        result.extend(f'{letter}_thumb_{j}' for j in ('cmc_flex','cmc_abd','mcp','ip'))
        for finger in ('index_finger','middle_finger','ring_finger','pinky'):
            result.extend(f'{letter}_{finger}_{j}' for j in ('mcp_flex','mcp_abd','pip','dip'))
    return result

def indices(native_names):
    names=list(native_names)
    if len(names)!=54 or len(set(names))!=54 or set(names)!=set(canonical_names()):
        raise ValueError('Joint names must match canonical full54 exactly')
    return np.asarray([names.index(n) for n in canonical_names()],dtype=np.int64)

def validate_observation(obs):
    required=set(IMAGE_KEYS.values())|{'observation/state','prompt'}
    if set(obs)!=required: raise ValueError('Unexpected/missing actor fields: '+str(set(obs)^required))
    q=np.asarray(obs['observation/state'])
    if q.shape!=(54,) or not np.isfinite(q).all(): raise ValueError('Invalid full54 measured state')
    for key in IMAGE_KEYS.values():
        im=np.asarray(obs[key])
        if im.dtype!=np.uint8 or im.shape!=(480,848,3): raise ValueError('Expected raw RGB uint8: '+key)
    if not isinstance(obs['prompt'],str) or not obs['prompt'].strip() or len(obs['prompt'])>2048:
        raise ValueError('Invalid task prompt')

def from_capture(sample,native_names,reset_id,prompt=PROMPT):
    meta=sample['meta']
    if meta['reset_id']!=reset_id: raise ValueError('Stale camera after reset')
    if meta['modalities']!=['rgb']: raise ValueError('S6 actor requires RGB capture contract')
    obs={key:np.asarray(sample['frames'][stream]['rgb']).copy() for stream,key in IMAGE_KEYS.items()}
    obs['observation/state']=np.asarray(meta['joint_positions_rad'],np.float32)[indices(native_names)].copy()
    obs['prompt']=prompt
    validate_observation(obs)
    return obs

def validate_actions(actions):
    actions=np.asarray(actions,dtype=np.float32)
    if actions.shape!=(100,27) or not np.isfinite(actions).all():
        raise ValueError('Expected finite absolute right27 actions [100,27]')
    return actions.copy()

def check_metadata(meta,expected_policy_family='pi05'):
    # Legacy pi0.5 services predate the explicit identity field. ACT must opt in
    # at both ends; its 27D model must never masquerade as a padded 32D model.
    if expected_policy_family not in ('pi05','act'):
        raise ValueError('Unsupported expected policy family')
    family=meta.get('policy_family','pi05')
    if family!=expected_policy_family:
        raise ValueError('Policy family mismatch: expected '+expected_policy_family+', got '+str(family))
    expected=dict(observation_dim=54,effective_action_dim=27,model_action_dim=27 if family=='act' else 32,
                  action_horizon=100,control_hz=30,action_units='rad',action_space='absolute_joint_targets')
    for k,v in expected.items():
        if meta.get(k)!=v: raise ValueError('Policy metadata mismatch: '+k)
    if meta.get('canonical_joint_names')!=canonical_names() or meta.get('output_joint_names')!=canonical_names()[27:]:
        raise ValueError('Policy joint order mismatch')

def pack_npz(values,metadata):
    out=io.BytesIO()
    np.savez(out,**values,_metadata_json=np.asarray(json.dumps(metadata,sort_keys=True)))
    return out.getvalue()

def unpack_npz(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as data:
        meta=json.loads(str(data['_metadata_json'].item()))
        values={k:data[k].copy() for k in data.files if k!='_metadata_json'}
    if 'prompt' in values: values['prompt']=str(values['prompt'].item())
    return values,meta

def observation_digest(obs):
    h=hashlib.sha256()
    for key in sorted(obs):
        value=obs[key]
        h.update(key.encode())
        h.update(value.encode() if isinstance(value,str) else np.asarray(value).tobytes())
    return h.hexdigest()
