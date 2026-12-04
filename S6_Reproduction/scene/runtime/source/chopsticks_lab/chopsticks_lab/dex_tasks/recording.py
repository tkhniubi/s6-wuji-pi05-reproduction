"""Lossless simulator record with explicit causal timing and modality separation.

This raw schema is independent of any training library. Exporters must select
observable fields explicitly; simulator object/contact truth is privileged.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import base64


def file_fingerprint(path):
    path=Path(path)
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=digest.hexdigest())


def scene_provenance(scene):
    """Fingerprint actual loaded USD layers, plus the runtime builder sources."""
    import isaaclab.sim as sim_utils
    from pxr import UsdPhysics
    stage=sim_utils.get_current_stage()
    layers=[]
    for layer in stage.GetUsedLayers():
        if layer.realPath and Path(layer.realPath).is_file():layers.append(file_fingerprint(layer.realPath))
    root=Path(__file__).resolve().parents[4]
    sources=[]
    for folder in ('source/chopsticks_lab/chopsticks_lab/dex_tasks','source/chopsticks_lab/chopsticks_lab/dual_teleop'):
        sources.extend(file_fingerprint(p) for p in sorted((root/folder).glob('*.py')))
    for rel in ('scripts/teleop/dual_sim.py','assets/source/dex_task_references/manifest.json'):
        path=root/rel
        if path.exists():sources.append(file_fingerprint(path))
    physics=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physics.append(dict(path=str(prim.GetPath()),attributes={a.GetName():str(a.Get()) for a in prim.GetAttributes()}))
    return dict(scene_metadata=scene.metadata,loaded_usd_layers=layers,builder_files=sources,
        physics_scenes=physics,scope='loaded USD layers and runtime builders; external textures/meshes tracked by asset manifests; not a portable full-scene archive')


def _write(stream, value):
    stream.enqueue(value)


class TaskTrajectoryRecorder:
    def __init__(self, root, scene, mode, arm_ids, hand_ids, mount_ids, control_config,
                 control_policy='X_RIGHT_ARM_Y_LEFT_ARM_GLOVES_INDEPENDENT', provenance_snapshot=None,
                 collection=None, replay_contract=None):
        self.root=Path(root);self.scene=scene;self.mount_ids=mount_ids
        from .json_writer import JsonWriter
        names=('control','privileged','contacts','annotations','inputs')
        self.writer=JsonWriter(self.root,[n+'.jsonl' for n in names])
        for n in names:setattr(self,n,self.writer.stream(n+'.jsonl'))
        self.count=0;self.latest_reset=0;self.latest_time=0.
        self.joint_names=scene.robot.joint_names
        canonical=[]
        for side in ('left','right'):
            canonical+=list(arm_ids[side])+list(hand_ids[side])
        self.manifest=dict(schema='dex_teleop_raw.v1',status='OPEN',
            created_utc=datetime.now(timezone.utc).isoformat(),data_origin='simulation',input_mode=mode,
            task_id=scene.metadata['task']['task_id'],task=scene.metadata['task'],
            joints_native=self.joint_names,canonical_indices=canonical,
            joints_canonical=[self.joint_names[i] for i in canonical],
            joint_limits_canonical_rad=scene.robot.data.joint_pos_limits[0,canonical].tolist(),
            control_config=control_config,
            canonical_order='left_arm7,left_hand20,right_arm7,right_hand20',
            physics_hz=240,camera_hz_sim=30,units='meters_radians_seconds',quaternion='WXYZ',
            action='absolute_joint_position_target_after_limits_and_slew_rate',
            auxiliary_action=('dq_target: actual implicit-drive velocity feedforward, rad/s; '
                              'q_target remains the 54D learning action'),
            input_control=control_policy,
            active_semantics='active=arm_tracker_gate; hand_active=per_hand_fresh_glove_and_enabled',
            timing='control[k]: observation before step k, action applied during k -> k+1; camera.completed_step k aligns observation[k], NEVER action[k-1]',
            force_source='SIMULATED_ACTUATOR_TORQUE_AND_CONTACT_IMPULSE_NOT_REAL_SENSOR',
            contact_log_hz_sim=control_config.get('simulation_runtime',{}).get('diagnostic_contact_hz',240),
            contact_sampling='ONE_PHYSICS_SUBSTEP_AT_LOG_TIME_NOT_INTEGRATED_FORCE',
            privileged_hz_sim=30,
            privileged_files=['privileged.jsonl','contacts.jsonl'],
            camera_arrays='cameras/sample_*.npz (RGB uint8; optional depth_m float32, depth_valid bool)',
            camera_modalities=scene.metadata['cameras'].get('active_modalities',['rgb','depth_m','depth_valid']),
            camera_index='cameras/frames.jsonl',episode_boundary='reset_id changes; never train across reset',
            task_success_verified=False,real_hardware_command_count=0)
        self.manifest['provenance']=scene_provenance(scene) if provenance_snapshot is None else provenance_snapshot
        self.manifest['provenance_capture']='CLIP_START' if provenance_snapshot is None else 'SESSION_START'
        self.manifest['collection'] = collection or {}
        self.replay_contract = replay_contract
        if replay_contract:
            from ..dual_teleop.session import atomic_json
            atomic_json(self.root/'replay_contract.json', replay_contract)
            atomic_json(self.root/'scene_spec.json', collection or {'profile':'BASELINE'})
            self.manifest['replay_initial_state'] = 'episode_initial_state.json'
        self._manifest()

    def _manifest(self):
        temp=self.root/'trajectory_manifest.json.tmp'
        temp.write_text(json.dumps(self.manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        temp.replace(self.root/'trajectory_manifest.json')

    def input_packet(self, kind, data, receipt_time):
        if kind=='tracker':payload=dict(binary_base64=base64.b64encode(data).decode('ascii'))
        else:
            try:payload=json.loads(data) if isinstance(data,(str,bytes)) else data
            except (ValueError,UnicodeError):payload=dict(rejected_unparseable_base64=base64.b64encode(data).decode('ascii'))
        _write(self.inputs,dict(kind=kind,receipt_monotonic_s=receipt_time,payload=payload))

    def contact(self, step, paths, points):
        _write(self.contacts,dict(completed_step=step,reset_id=self.latest_reset,
            paths=paths,points=points,source='PHYSX_PRIVILEGED',impulse_units='N*s'))

    def label(self, outcome):
        if outcome not in ('success','failure','discard'):raise ValueError(outcome)
        _write(self.annotations,dict(reset_id=self.latest_reset,simulation_time_s=self.latest_time,
            outcome=outcome,source='OPERATOR_BUTTON_NOT_AUTOMATIC_TASK_VERIFICATION'))
        self.annotations.flush()

    def before(self, step, reset_id, targets, phase, reason, active, coordinator, hand_active=None,
               velocity_targets=None):
        r=self.scene.robot;self.latest_reset=reset_id;self.latest_time=step/240
        if self.count == 0 and self.replay_contract:
            from .scene_state import capture_state
            from ..dual_teleop.session import atomic_json
            atomic_json(self.root/'episode_initial_state.json', capture_state(self.scene, targets, step=step))
        action=dict(q_target=targets[0].tolist())
        if velocity_targets is not None: action['dq_target']=velocity_targets[0].tolist()
        return dict(step=step,simulation_time_s=step/240,wall_monotonic_s=time.monotonic(),reset_id=reset_id,
            phase=phase,reason=reason,active=active,hand_active=hand_active or {},
            observation=dict(q=r.data.joint_pos[0].tolist(),dq=r.data.joint_vel[0].tolist(),
                mount_pose_wxyz={s:r.data.body_link_pose_w[0,i,:7].tolist() for s,i in self.mount_ids.items()}),
            action=action,
            input_quality=dict(gloves={s:dict(seq=v.seq,source_time=v.source_time,confidence=v.confidence)
                for s,v in coordinator.hands.samples.items()}))

    def after(self, row):
        r=self.scene.robot
        row['next_observation']=dict(q=r.data.joint_pos[0].tolist(),dq=r.data.joint_vel[0].tolist())
        _write(self.control,row)
        if (row['step']+1)%8==0:
            _write(self.privileged,dict(completed_step=row['step']+1,reset_id=row['reset_id'],
                object_states_wxyz={n:o.data.root_state_w[0].tolist() for n,o in self.scene.objects.items()},
                applied_actuator_torque=r.data.applied_torque[0].tolist(),
                task_runtime=self.scene.task_runtime.state() if getattr(self.scene,'task_runtime',None) else None))
        self.count+=1
        if self.count%240==0:
            for f in (self.control,self.privileged,self.contacts,self.inputs):f.flush()

    def close(self, complete):
        written=self.writer.finish()
        complete=bool(complete and not written['dropped'] and not written['error'])
        self.manifest['trajectory_writer']=written
        self.manifest.update(status='COMPLETE' if complete else 'INCOMPLETE',control_steps=self.count,
            closed_utc=datetime.now(timezone.utc).isoformat())
        self.manifest['sha256']={}
        files = ['control.jsonl','privileged.jsonl','contacts.jsonl','annotations.jsonl','inputs.jsonl','cameras/frames.jsonl','cameras/rig.json']
        if self.replay_contract:
            files += [n for n in ('scene_spec.json','replay_contract.json','episode_initial_state.json')
                      if (self.root/n).is_file()]
        for name in files:
            h=hashlib.sha256()
            with (self.root/name).open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
            self.manifest['sha256'][name]=h.hexdigest()
        writer_file=self.root/'cameras/writer_summary.json'
        if writer_file.exists():
            self.manifest['camera_writer']=json.loads(writer_file.read_text())
            self.manifest['sha256']['cameras/writer_summary.json']=hashlib.sha256(writer_file.read_bytes()).hexdigest()
        self._manifest()
