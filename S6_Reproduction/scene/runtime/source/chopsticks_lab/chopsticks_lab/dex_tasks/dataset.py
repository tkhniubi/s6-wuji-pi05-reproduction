"""Causal image/control alignment and a small dependency-free NumPy dataset.

This intermediate representation is not advertised as a third-party format.
Third-party exporters read this explicit contract instead of guessing ordering.
"""
import hashlib
import json
from pathlib import Path
import shutil

CAMERAS=('global','left_wrist','right_wrist')


def read_manifest(root,verify_hashes=True):
    root=Path(root);m=json.loads((root/'trajectory_manifest.json').read_text())
    if m.get('schema')!='dex_teleop_raw.v1' or m.get('status')!='COMPLETE':
        raise ValueError('only complete dex_teleop_raw.v1 recordings can be exported')
    if m.get('physics_hz')!=240 or m.get('camera_hz_sim')!=30:raise ValueError('unexpected clock ratio')
    if len(m.get('joints_native',[]))!=54 or sorted(m.get('canonical_indices',[]))!=list(range(54)):
        raise ValueError('invalid 54-joint contract')
    if verify_hashes:
        for name,expected in m['sha256'].items():
            if (root/name).resolve().is_relative_to(root.resolve()) is False:raise ValueError('unsafe data filename')
            h=hashlib.sha256()
            with (root/name).open('rb') as f:
                for block in iter(lambda:f.read(1048576),b''):h.update(block)
            if h.hexdigest()!=expected:raise ValueError('raw recording hash mismatch: '+name)
    return m


def align_records(camera_rows,control_rows,horizon=8):
    """Yield (frame, current observation, target at end of 30Hz interval).

    A frame at completed_step=k was rendered after k-1 -> k. It observes q[k],
    never q[k-1]. Action is the last rate-limited target in k .. k+7. Reset
    crossings and missing control steps are excluded rather than interpolated.
    """
    from collections import deque
    stream=iter(control_rows);window=deque();last_step=-1
    for frame in camera_rows:
        k=frame['completed_step']
        if k<=last_step:raise ValueError('non-increasing camera steps')
        last_step=k
        while window and window[0]['step']<k:window.popleft()
        while not window or window[-1]['step']<k+horizon-1:
            try:row=next(stream)
            except StopIteration:break
            if window and row['step']<=window[-1]['step']:raise ValueError('non-increasing controls')
            if row['step']>=k:window.append(row)
        segment=[r for r in window if k<=r['step']<k+horizon]
        if len(segment)!=horizon or [r['step'] for r in segment]!=list(range(k,k+horizon)):continue
        if any(r['reset_id']!=frame['reset_id'] for r in segment):continue
        yield frame,segment[0],segment[-1]


def _jsonl(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)


def check_episode_input_quality(control_rows,selected_ids,required_hands):
    """Success labels cannot turn faulted/no-input episodes into demonstrations."""
    active={rid:set() for rid in selected_ids}
    for row in control_rows:
        rid=row['reset_id']
        if rid not in active:continue
        if row['phase']=='FAULT':raise ValueError(f'episode {rid} contains an input/control fault; review and recollect')
        # Legacy records coupled fingers to arm clutches; newer ones explicitly
        # carry independent per-hand input. Arm motion alone is not glove input.
        active[rid].update(side for side,enabled in row.get('hand_active',row['active']).items() if enabled)
    for rid,sides in active.items():
        if not set(required_hands)<=sides:raise ValueError(f'episode {rid} lacks active input for required hands')


def export_numpy(raw,output,allow_diagnostic=False,image_size=224):
    import cv2
    import numpy as np
    raw=Path(raw).resolve();output=Path(output).resolve();m=read_manifest(raw)
    if m['input_mode']!='live' and not allow_diagnostic:
        raise ValueError('hold/synthetic records are diagnostic, not human demonstrations; use --allow-diagnostic only for pipeline tests')
    if not m.get('task_id'):raise ValueError('missing task identity')
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    annotations={}
    for row in _jsonl(raw/'annotations.jsonl'):annotations[row['reset_id']]=row
    if not allow_diagnostic:
        selected={rid for rid,label in annotations.items() if label['outcome']=='success'}
        check_episode_input_quality(_jsonl(raw/'control.jsonl'),selected,m['task']['required_hands'])
    frames=list(_jsonl(raw/'cameras/frames.jsonl'))
    groups={};alignments=[];indices=m['canonical_indices']
    for frame,first,last in align_records(frames,_jsonl(raw/'control.jsonl')):
        rid=frame['reset_id'];label=annotations.get(rid,{}).get('outcome','unlabeled')
        if not allow_diagnostic and label!='success':continue
        q=np.asarray(first['observation']['q'],np.float32)
        if not np.allclose(q,np.asarray(frame['joint_positions_rad']),atol=1e-5,rtol=0):
            raise ValueError('camera and observation timestamps do not match measured q')
        file=raw/'cameras'/frame['arrays_file']
        if file.resolve().parent!=raw/'cameras':raise ValueError('unsafe frame filename')
        expected=frame.get('arrays_sha256')
        if not expected or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError('camera array hash mismatch: '+file.name)
        with np.load(file,allow_pickle=False) as sample:
            images=[]
            for camera in CAMERAS:
                rgb=sample[camera+'_rgb']
                if rgb.dtype!=np.uint8 or rgb.shape!=(480,848,3):raise ValueError('invalid original RGB')
                # Letterbox preserves field of view and does not distort objects.
                scale=image_size/max(rgb.shape[:2]);w=round(rgb.shape[1]*scale);h=round(rgb.shape[0]*scale)
                canvas=np.zeros((image_size,image_size,3),np.uint8)
                canvas[(image_size-h)//2:(image_size-h)//2+h,(image_size-w)//2:(image_size-w)//2+w]=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
                images.append(canvas)
        g=groups.setdefault(rid,dict(state=[],actions=[],velocity=[],images=[],timestamps=[],active=[],hand_active=[],steps=[]))
        target=np.asarray(last['action']['q_target'],np.float32)
        if q.shape!=(54,) or target.shape!=(54,) or not np.isfinite(q).all() or not np.isfinite(target).all():
            raise ValueError('invalid joint observation or target')
        g['state'].append(q[indices]);g['actions'].append(target[indices])
        g['velocity'].append(np.asarray(first['observation']['dq'],np.float32)[indices])
        g['images'].append(np.stack(images));g['timestamps'].append(frame['simulation_time_s'])
        g['active'].append([first['active'][s] for s in ('left','right')]);g['steps'].append(frame['completed_step'])
        g['hand_active'].append([first.get('hand_active',first['active']).get(s,False) for s in ('left','right')])
        alignments.append(dict(reset_id=rid,frame_step=frame['completed_step'],observation_step=first['step'],
            action_step=last['step'],source_npz=str(file),operator_label=label,
            cameras=frame['cameras']))
    if not groups:raise ValueError('no eligible, synchronized frames; successful operator labels are required for normal export')
    episodes=[]
    for rid,g in groups.items():
        if len(g['steps'])>1 and not np.all(np.diff(g['steps'])==8):
            raise ValueError('missing frames inside episode; split or recollect instead of hiding time gaps')
        p=output/f'episode_{rid:06d}';p.mkdir()
        for key,value in g.items():np.save(p/(key+'.npy'),np.asarray(value),allow_pickle=False)
        episodes.append(dict(id=rid,frames=len(g['state']),directory=p.name,label=annotations.get(rid,{}).get('outcome','diagnostic')))
    with (output/'alignment.jsonl').open('w') as f:
        for row in alignments:f.write(json.dumps(row)+'\n')
    result=dict(schema='dex_numpy_dataset.v1',source=str(raw),task_id=m['task_id'],
        collection=m.get('collection',{}),
        fps=30,joints=m['joints_canonical'],joint_limits_rad=m['joint_limits_canonical_rad'],cameras=CAMERAS,image_size=image_size,
        action_type=m['action'],action_target_offset_physics_steps=7,episodes=episodes,
        data_quality='DIAGNOSTIC_ONLY' if m['input_mode']!='live' or any(ep['label']!='success' for ep in episodes) else 'OPERATOR_LABELED',
        observable_features=['state','velocity','images'],privileged_features_exported=False,
        source_manifest_sha256=hashlib.sha256((raw/'trajectory_manifest.json').read_bytes()).hexdigest())
    (output/'dataset.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
