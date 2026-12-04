"""Idempotent cron tick: metadata polling -> sbatch preparation -> smoke -> formal -> 2k acceptance.

This performs no ML computation and never holds an allocation while waiting for uploads.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
from common import ROOT,EXP,SETTINGS,read,write,event,now,snapshot
from preflight_contract import verify_deployment,verify_smoke_report

STATE=EXP/'records/state.json'
MARKER='# TKH_S6_300_20261101_AUTORUN'
SLURM='/opt/gridview/slurm/bin/'
ACTIVE={'RUNNING','PENDING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING'}


def command(argv,timeout=120):
    event('command',argv=[str(x) for x in argv])
    result=subprocess.run([str(x) for x in argv],capture_output=True,text=True,timeout=timeout)
    event('command_result',argv=[str(x) for x in argv],returncode=result.returncode,
          stdout=result.stdout,stderr=result.stderr)
    if result.returncode:
        raise RuntimeError('Command failed: '+str(argv))
    return result.stdout


def submit(state,key,script,args=(),options=()):
    if key in state['jobs']:
        return
    if key in state.get('submission_intents',{}):
        raise RuntimeError('Ambiguous prior submission; check job registry before retry: '+key)
    state.setdefault('submission_intents',{})[key]=now()
    write(STATE,state)
    argv=['/usr/bin/python3',ROOT/'config/submit_tkh_job.py',*options,
          '--job-name=TKH_s6_300_'+key,EXP/'config'/script,*args]
    output=command(argv)
    record=json.loads(output.strip().splitlines()[-1])
    assert record['job_id'].isdigit()
    state['jobs'][key]=dict(job_id=record['job_id'],submitted_at=now(),args=list(args),script=script)
    state['submission_intents'].pop(key)
    write(STATE,state)
    event('submitted',phase=key,job_id=record['job_id'])


def job_states(state):
    ids=[r['job_id'] for r in state['jobs'].values()]
    if not ids:
        return {}
    # Only our registered job IDs, not other users' jobs or this shared account's other projects.
    result=command([SLURM+'sacct','-n','-P','--starttime='+state['created_at'][:10],'-j',','.join(ids),
                    '--format=JobIDRaw,State,ExitCode,ElapsedRaw'],timeout=30)
    result_rows={}
    for line in result.splitlines():
        cols=line.split('|')
        if len(cols)>=4 and cols[0] in ids:
            result_rows[cols[0]]=dict(state=cols[1].split()[0],exit_code=cols[2],elapsed=cols[3])
    for key,job in state['jobs'].items():
        if job['job_id'] in result_rows:
            job.update(result_rows[job['job_id']])
    return {key:job.get('state','ACCOUNTING_PENDING') for key,job in state['jobs'].items()}


def require_success(key,states,state):
    status=states.get(key)
    if status=='COMPLETED':
        assert state['jobs'][key]['exit_code']=='0:0', (key,state['jobs'][key])
        return True
    if status is None or status in ACTIVE or status=='ACCOUNTING_PENDING':
        return False
    raise RuntimeError('Slurm job failed: '+key+' '+str(status))


def metrics(model,phase):
    run=(EXP/f'act/runs/{phase}' if model=='act' else EXP/f'pi05/checkpoints/pi05_s6_300_v1/{phase}')
    file=run/'metrics.jsonl'
    rows=[]
    if file.exists():
        lines=file.read_text().splitlines()
        for i,line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i!=len(lines)-1:
                    raise
                # A writer may be in the middle of its final line; retry next tick.
    return run,rows


def accept(model,target):
    run,rows=metrics(model,'formal')
    stepkey='step' if model=='act' else 'completed_steps'
    trains=[r for r in rows if r['event']=='train']
    validations=[r for r in rows if r['event']=='validation' and r[stepkey]>0]
    for r in trains:
        for key in ['loss','grad_norm']:
            assert math.isfinite(r[key]), ('Nonfinite training metric',model,r)
    for r in validations:
        key='episode_macro_l1' if model=='act' else 'flow_loss'
        assert math.isfinite(r[key]), ('Nonfinite validation',model,r)
    if not trains or max(r[stepkey] for r in trains)<target:
        return None
    if not any(r[stepkey]>=target for r in validations):
        return None
    marker=run/'checkpoint_status.json'
    if not marker.exists() or read(marker)['step']<target or read(marker)['status']!='PASS':
        return None
    if model=='act':
        assert any(r['event']=='replica_check' and r['step']>=target and r['status']=='PASS' for r in rows)
        assert (run/'best.pt').is_file() and (run/'latest.pt').is_file()
    else:
        best=read(run/'best_validation.json')
        assert (run/'best'/str(best['completed_steps'])).is_dir()
    return dict(status='PASS',accepted_at=now(),monitored_through_steps=target,
                latest_observed_step=max(r[stepkey] for r in trains),
                finite_losses=True,validation=True,checkpoint=True,
                automatic_monitoring_ended=True,training_continues_to=read(SETTINGS)['steps'])


def resources(model):
    mem=read(SETTINGS).get('pi05_memory_gib',384)
    if model=='act':
        manifest=read(EXP/'act/cache/data224_v1/manifest.json')
        total=sum((EXP/'act/cache/data224_v1'/f'episode_{r["episode_index"]:06d}'/name).stat().st_size
                  for r in manifest['episodes'] for name in r['cache_sha256'])
        quantum=read(SETTINGS).get('act_cache_memory_rounding_gib',32)
        mem=max(128,math.ceil((total/2**30+64)/quantum)*quantum)
        assert mem<=768, 'ACT cache exceeds staging memory policy; review storage strategy.'
    return ['--mem='+str(mem)+'G','--gres=gpu:'+str(read(SETTINGS)['gpus_per_job'])]


def formal_options(model):
    _,rows=metrics(model,'smoke')
    # Estimate from the resumed segment, excluding initialization/compilation.
    key='step' if model=='act' else 'completed_steps'
    timekey='elapsed_seconds' if model=='act' else 'elapsed_train_loop_seconds'
    trains=[r for r in rows if r['event']=='train' and r[key]>=60]
    estimate=0
    if len(trains)>=2:
        first,last=trains[0],trains[-1]
        estimate=(last[timekey]-first[timekey])/(last[key]-first[key])
    # Room for full validation/checkpoint I/O; no promise this predicts walltime exactly.
    hours=max(4 if model=='act' else 12,math.ceil(estimate*read(SETTINGS)['steps']*1.7/3600+3))
    assert hours<=14*24, ('Estimated walltime exceeds partition max',model,hours)
    event('walltime_estimate',model=model,seconds_per_step=estimate,requested_hours=hours)
    return [*resources(model),'--time='+str(hours)+':00:00']


def retire_previous_formal(state,model):
    migration=state.get('migration')
    if not migration:
        return True
    # Never retire the held 4-GPU job until a fresh, matching 2-GPU smoke passes.
    verify_smoke_report(model)
    assert read(SETTINGS)['gpus_per_job']==2
    old=migration['held_formal_jobs'][model]
    assert state['superseded_four_gpu_jobs'][model+'_formal']['job_id']==old
    if model in migration.get('replacements',{}):
        return True
    import re
    def inspect():
        output=command([SLURM+'scontrol','show','job',old,'--oneliner'],timeout=30)
        fields=dict(re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)',output))
        assert fields['JobId']==old
        assert fields['JobName']=='TKH_s6_300_'+model+'_formal'
        assert fields['Comment']=='TKH:s6:300-20261101:'+model
        assert fields['TresPerNode']=='gres:gpu:4'
        assert fields.get('RunTime')=='00:00:00', 'Old job has started; inspect before replacement'
        return fields
    info=inspect()
    if info['JobState']=='PENDING':
        assert info['Reason']=='JobHeldUser', 'Old formal job must remain user-held during migration'
        command([SLURM+'scancel',old],timeout=30)
        event('retired_four_gpu_job',model=model,old_job_id=old,reason='Matching two-GPU smoke/resume passed')
        info=inspect()
    if info['JobState']=='COMPLETING':
        return False
    assert info['JobState']=='CANCELLED', ('Unexpected old job state',old,info['JobState'])
    migration.setdefault('replacements',{})[model]=dict(old_job_id=old,retired_at=now(),
        old_state='CANCELLED',two_gpu_smoke_verified=True)
    write(STATE,state)
    return True


def remove_schedule():
    current=subprocess.run(['/usr/bin/crontab','-l'],capture_output=True,text=True)
    if current.returncode==0 and MARKER in current.stdout:
        remaining='\n'.join(line for line in current.stdout.splitlines() if MARKER not in line)+'\n'
        path=EXP/'records/crontab_after_completion.txt'
        path.write_text(remaining)
        command(['/usr/bin/crontab',path])
        event('schedule_removed',reason='both formal jobs accepted through initial monitoring')


def tick():
    cfg=read(SETTINGS)
    state=read(STATE) if STATE.exists() else dict(stage='WAITING_FOR_UPLOAD',created_at=now(),jobs={},accepted={},next_upload_check=0)
    state['last_tick']=now()
    write(EXP/'records/heartbeat.json',dict(time=now(),pid=os.getpid(),stage=state['stage']))
    if state['stage'] in ['MONITORING_COMPLETE','BLOCKED']:
        if state['stage']=='MONITORING_COMPLETE':
            remove_schedule()
        return
    if (EXP/'STOP').exists():
        state['paused_by_stop_file']=True
        write(STATE,state)
        return
    state.pop('paused_by_stop_file',None)
    try:
        if not state['jobs']:
            if time.time()<state['next_upload_check']:
                write(STATE,state)
                return
            snap=snapshot(Path(cfg['dataset_root']))
            event('upload_check',snapshot=snap,settings=dict(batch=cfg['global_batch'],steps=cfg['steps'],val=cfg['validation_episodes']))
            previous=state.get('previous_snapshot',{})
            state['previous_snapshot']=snap
            state['last_upload_check']=now()
            state['next_upload_check']=time.time()+cfg['upload_poll_seconds']
            stable=(snap.get('ready_candidate') and previous.get('ready_candidate') and snap==previous)
            write(STATE,state)
            if not stable or not cfg['automatic_submission_enabled']:
                return
            verify_deployment()
            assert read(EXP/'records/cpu_tests.json')['status']=='PASS'
            state['stage']='PREPARING_DATA'
            submit(state,'prepare','prepare.sbatch')
        states=job_states(state)
        if not require_success('prepare',states,state):
            write(STATE,state)
            return
        assert read(EXP/'records/READY.json')['status']=='PASS'
        verify_deployment()
        assert cfg['automatic_submission_enabled'], 'Deployment not armed'
        for model in ['pi05','act']:
            if model in state['accepted'] or model in state.get('model_errors',{}):
                continue
            try:
                short=model+'_smoke'
                formal=model+'_formal'
                if short not in state['jobs']:
                    submit(state,short,model+'.sbatch',['smoke'],[*resources(model),'--time=04:00:00'])
                    continue
                if not require_success(short,states,state):
                    continue
                verify_smoke_report(model)
                if formal not in state['jobs']:
                    if not retire_previous_formal(state,model):
                        continue
                    submit(state,formal,model+'.sbatch',['formal'],formal_options(model))
                    if state.get('migration'):
                        state['migration']['replacements'][model]['new_job_id']=state['jobs'][formal]['job_id']
                        write(STATE,state)
                    continue
                require_success(formal,states,state)  # Reject failed runs even if old metrics reached 2k.
                result=accept(model,cfg['monitor_steps'])
                if result:
                    state['accepted'][model]=result
                    write(EXP/f'records/{model}_initial_monitor_PASS.json',result)
                    event('initial_monitor_pass',model=model,**result)
                elif states.get(formal)=='COMPLETED':
                    raise RuntimeError('Formal run completed without required initial checks: '+model)
            except Exception as error:
                # One model's OOM/failed smoke must not abandon monitoring the other model.
                state.setdefault('model_errors',{})[model]=dict(error=str(error),time=now())
                event('model_blocked',model=model,error=str(error),traceback=traceback.format_exc())
        if len(state['accepted'])==2:
            state['stage']='MONITORING_COMPLETE'
        elif len(state['accepted'])+len(state.get('model_errors',{}))==2:
            state['stage']='BLOCKED'
            state['error']='See model_errors; all remaining models need intervention.'
        else:
            state['stage']='TRAINING_PIPELINE'
        write(STATE,state)
        if state['stage']=='MONITORING_COMPLETE':
            remove_schedule()
    except Exception as error:
        state['stage']='BLOCKED'
        state['error']=str(error)
        state['error_at']=now()
        write(STATE,state)
        event('pipeline_blocked',error=str(error),traceback=traceback.format_exc())
        raise


def main():
    if os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Controller runs on login node; it submits compute with sbatch.')
    (EXP/'records').mkdir(parents=True,exist_ok=True)
    with (EXP/'records/controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        tick()


if __name__=='__main__':
    main()
