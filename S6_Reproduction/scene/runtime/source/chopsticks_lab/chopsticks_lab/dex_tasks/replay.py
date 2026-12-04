"""Validated raw action replay, never a source of new human demonstrations."""
import json
import math
from pathlib import Path

from .dataset import read_manifest, _jsonl, check_episode_input_quality
from .scene_state import validate_state
from .clip_library import is_trashed, OUTCOME_LABELS


def episode_quality(root, allow_diagnostic=False, *, require_success=True):
    root = Path(root)
    manifest = read_manifest(root)
    rows = list(_jsonl(root/'control.jsonl'))
    labels = {r['reset_id']: r['outcome'] for r in _jsonl(root/'annotations.jsonl')}
    ids = {r['reset_id'] for r in rows}
    if len(ids) != 1 or not rows or require_success and labels.get(next(iter(ids))) != 'success':
        raise ValueError('requires one complete operator-OK episode')
    if manifest['input_mode'] != 'live' and not allow_diagnostic:
        raise ValueError('synthetic data cannot count as human demonstrations')
    if manifest['input_mode'] == 'live' and require_success:
        check_episode_input_quality(rows, ids, manifest['task']['required_hands'])
    if require_success and any(r['phase'] == 'FAULT' for r in rows):
        raise ValueError('recording contains a control fault')
    first = rows[0]['step']
    if [r['step'] for r in rows] != list(range(first, first+len(rows))):
        raise ValueError('missing or repeated physics action steps')
    frames = list(_jsonl(root/'cameras/frames.jsonl'))
    if len(frames) < 2 or any(b['completed_step']-a['completed_step'] != 8 for a, b in zip(frames, frames[1:])):
        raise ValueError('incomplete camera sequence')
    # Camera NPZs have their own digests; read_manifest verifies the index digest.
    import hashlib
    for frame in frames:
        p = (root/'cameras'/frame['arrays_file']).resolve()
        if p.parent != (root/'cameras').resolve() or not frame.get('arrays_sha256'):
            raise ValueError('invalid camera array reference')
        if hashlib.sha256(p.read_bytes()).hexdigest() != frame['arrays_sha256']:
            raise ValueError('camera array checksum mismatch')
    return manifest, rows


def discover(roots, task_id, *, allow_diagnostic=False):
    entries = {}
    for root in roots:
        for path in Path(root).glob('**/trajectory_manifest.json'):
            if is_trashed(path):
                continue
            try:
                m = json.loads(path.read_text())
                if m.get('task_id') != task_id or m.get('status') not in ('COMPLETE', 'INCOMPLETE'):
                    continue
                if m.get('input_mode') != 'live' and not allow_diagnostic:
                    continue
                labels = list(_jsonl(path.parent/'annotations.jsonl'))
                outcome = labels[-1].get('outcome') if labels else None
                ready = all((path.parent/n).is_file() for n in
                            ('episode_initial_state.json', 'replay_contract.json'))
                entries[str(path.parent.resolve())] = dict(path=str(path.parent.resolve()),
                    label=path.parent.name+' | '+OUTCOME_LABELS.get(outcome, 'UNL'),
                    created_utc=m.get('created_utc', ''), status=m['status'], outcome=outcome,
                    profile=m.get('collection', {}).get('profile', '-'),
                    has_snapshot=ready, diagnostic=m.get('input_mode') != 'live')
            except (ValueError, OSError, KeyError):
                continue
    return sorted(entries.values(), key=lambda x: x['path'], reverse=True)


class ActionReplay:
    state_only = False
    def __init__(self, root, contract, *, allow_diagnostic=False, include_unsuccessful=False):
        self.root = Path(root).resolve()
        self.manifest, self.rows = episode_quality(root, allow_diagnostic,
                                                  require_success=not include_unsuccessful)
        for name in ('episode_initial_state.json', 'replay_contract.json'):
            if name not in self.manifest['sha256']:
                raise ValueError('legacy clip lacks a verified recording-start snapshot')
        self.initial = json.loads((self.root/'episode_initial_state.json').read_text())
        recorded = json.loads((self.root/'replay_contract.json').read_text())
        if recorded['fingerprint'] != contract['fingerprint']:
            raise ValueError('replay environment/configuration differs; use the matching version')
        validate_state(self.initial, contract['joints_native'],
                       [b['name'] for b in contract['task']['bodies']])
        if self.initial['step'] != self.rows[0]['step']:
            raise ValueError('snapshot/action start is misaligned')
        if max(abs(a-b) for a, b in zip(self.initial['q'], self.rows[0]['observation']['q'])) > 1e-7:
            raise ValueError('snapshot and observation differ')
        limits = self.manifest['joint_limits_canonical_rad']
        indices = self.manifest['canonical_indices']
        for row in self.rows:
            target = row['action']['q_target']
            if len(target) != 54 or not all(math.isfinite(v) for v in target):
                raise ValueError('invalid action vector')
            if any(not lo-1e-6 <= target[i] <= hi+1e-6 for i, (lo, hi) in zip(indices, limits)):
                raise ValueError('recorded target violates joint limits')
            velocity_action(row, self.manifest)
        self.objects = {r['completed_step']: r['object_states_wxyz']
                        for r in _jsonl(self.root/'privileged.jsonl')}
        self.index = 0
        self.paused = False
        self.stopped = False
        self.max_joint_error = self.max_object_error = self.max_tcp_error = 0.
        self.end_joint_error = 0.

    @property
    def running(self):
        return not self.paused and not self.stopped and self.index < len(self.rows)

    def action(self):
        if not self.running:
            raise ValueError('replay is not advancing')
        return self.rows[self.index]['action']['q_target']

    def velocity_action(self):
        if not self.running:
            raise ValueError('replay is not advancing')
        return velocity_action(self.rows[self.index], self.manifest)

    def after(self, scene, mount_ids):
        row = self.rows[self.index]
        self.end_joint_error = max(abs(a-b) for a, b in
                                   zip(scene.robot.data.joint_pos[0].tolist(), row['next_observation']['q']))
        self.max_joint_error = max(self.max_joint_error, self.end_joint_error)
        objects = self.objects.get(row['step']+1)
        if objects:
            self.max_object_error = max(self.max_object_error, max(
                math.dist(scene.objects[n].data.root_pos_w[0].tolist(), value[:3]) for n, value in objects.items()))
        self.index += 1
        if self.index < len(self.rows):
            ref = self.rows[self.index]['observation'].get('mount_pose_wxyz', {})
            for side, body in mount_ids.items():
                if side in ref:
                    self.max_tcp_error = max(self.max_tcp_error, math.dist(
                        scene.robot.data.body_link_pose_w[0, body, :3].tolist(), ref[side][:3]))

    def report(self):
        return dict(schema='dex_action_replay_report.v1', source=str(self.root),
                    origin='action_replay', diagnostic=self.manifest['input_mode'] != 'live',
                    stopped=self.stopped,
                    completed=self.index == len(self.rows), steps=self.index, total=len(self.rows),
                    max_joint_error_rad=self.max_joint_error, final_joint_error_rad=self.end_joint_error,
                    max_object_position_error_m=self.max_object_error, max_tcp_position_error_m=self.max_tcp_error,
                    physical_task_success='NOT_VERIFIED',
                    human_demo_count_increment=0,
                    caveat='State restoration excludes hidden contact caches; task success is separate from tracking error.')


def velocity_action(row, manifest):
    """Replay the saved drive command; legacy position-only episodes use zero."""
    required = manifest.get('control_config', {}).get('simulation_runtime', {}).get('arm_velocity_feedforward', False)
    value = row['action'].get('dq_target')
    if value is None:
        if required:
            raise ValueError('feedforward recording lacks dq_target')
        return [0.] * 54
    if len(value) != 54 or not all(type(v) in (int,float) and math.isfinite(v) for v in value):
        raise ValueError('invalid recorded drive velocity')
    return value


class SavedStateReview(ActionReplay):
    """Review an old clip after controller/UI changes, without re-simulating it.

    Geometry must still match. This is not a physics replay acceptance result.
    """
    state_only = True

    def __init__(self, root, contract, *, allow_diagnostic=False):
        from bisect import bisect_right
        self.root = Path(root).resolve()
        self.manifest,self.rows = episode_quality(root,allow_diagnostic,require_success=False)
        recorded = json.loads((self.root/'replay_contract.json').read_text())
        for name in ('joints_native','task','layers','construction_inputs','cameras'):
            if recorded.get(name) != contract.get(name):
                raise ValueError('saved-state review geometry differs: '+name)
        for name in ('episode_initial_state.json','replay_contract.json'):
            if name not in self.manifest['sha256']:
                raise ValueError('unverified review-start snapshot')
        self.initial=json.loads((self.root/'episode_initial_state.json').read_text())
        validate_state(self.initial,contract['joints_native'],[b['name'] for b in contract['task']['bodies']])
        self.objects={r['completed_step']:r['object_states_wxyz']
                      for r in _jsonl(self.root/'privileged.jsonl')}
        self.object_steps=sorted(self.objects)
        self.bisect_right=bisect_right
        for row in self.rows:
            for name in ('q','dq'):
                values=row['next_observation'].get(name,[0.]*54)
                if len(values)!=54 or not all(math.isfinite(v) for v in values):
                    raise ValueError('invalid recorded joint state')
        for states in self.objects.values():
            if set(states)!=set(self.initial['objects']):
                raise ValueError('review object list differs')
            if any(len(v)!=13 or not all(math.isfinite(x) for x in v) for v in states.values()):
                raise ValueError('invalid recorded object state')
        if contract['task'].get('cutting'):
            raise ValueError('cutting topology requires a matching physics replay version')
        self.index=0
        self.paused=self.stopped=False

    def apply(self, scene):
        import torch
        row=self.rows[self.index]
        tensor=lambda value: torch.tensor([value],device=scene.robot.device,dtype=scene.robot.data.joint_pos.dtype)
        obs=row['next_observation']
        scene.robot.write_joint_state_to_sim(tensor(obs['q']),tensor(obs.get('dq',[0.]*54)))
        i=self.bisect_right(self.object_steps,row['step']+1)-1
        objects=self.objects[self.object_steps[i]] if i>=0 else self.initial['objects']
        for name,values in objects.items():
            obj=scene.objects[name]
            if self.initial['kinematic'][name]:obj.write_root_pose_to_sim(tensor(values[:7]))
            else:obj.write_root_state_to_sim(tensor(values))

    def after(self, scene, mount_ids):
        self.index+=1

    def report(self):
        return dict(schema='dex_saved_state_review.v1',source=str(self.root),origin='saved_state_review',
                    diagnostic=self.manifest['input_mode']!='live',stopped=self.stopped,
                    completed=self.index==len(self.rows),steps=self.index,total=len(self.rows),
                    physical_task_success='NOT_EVALUATED',physics_reexecution=False,
                    human_demo_count_increment=0,
                    caveat='Recorded joint states and sampled object poses only; no new physics acceptance.')
