"""Activate the reviewed two-GPU revision after its allocated CPU test succeeds."""
import fcntl
import re
from common import ROOT,EXP,SETTINGS,read,write,sha,event,now
from controller import command,SLURM,STATE
from arm_pipeline import freeze_deployment
from preflight_contract import ready


def main():
    with (EXP/'records/controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert (EXP/'STOP').exists(), 'Migration must be paused before activation'
        state=read(STATE)
        journal=read(EXP/'records/two_gpu_migration.json')
        assert state['migration']['id']=='two_gpu_20261102'
        assert set(state['jobs'])=={'prepare'} and state['jobs']['prepare']['state']=='COMPLETED'
        assert sha(EXP/'records/deployment_sha256.json')==journal['previous_deployment_sha256']
        cfg=read(SETTINGS)
        assert (cfg['gpus_per_job'],cfg['global_batch'],cfg['steps'])==(2,64,40000)
        test_id=journal['cpu_test_job_id']
        output=command([SLURM+'sacct','-X','-n','-P','--starttime=2026-11-02','-j',test_id,
                        '--format=JobIDRaw,State,ExitCode'],timeout=30)
        assert test_id+'|COMPLETED|0:0' in output, ('CPU test has not completed successfully',output)
        reports=read(EXP/'records/cpu_tests.json')
        assert reports['status']=='PASS'
        assert reports['reports']['ddp_core_test']['world_size']==2
        assert reports['reports']['pi05_config_test']['fsdp_devices']==2
        assert reports['reports']['control_test']['replacement_guards_passed']
        for model,job in state['migration']['held_formal_jobs'].items():
            raw=command([SLURM+'scontrol','show','job',job,'--oneliner'],timeout=30)
            fields=dict(re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)',raw))
            assert fields['JobState']=='PENDING' and fields['Reason']=='JobHeldUser'
            assert fields['JobName']=='TKH_s6_300_'+model+'_formal'
            assert fields['Comment']=='TKH:s6:300-20261101:'+model
            assert fields['TresPerNode']=='gres:gpu:4' and fields['RunTime']=='00:00:00'
        manifest=freeze_deployment()
        ready()  # Metadata and small source hashes only, no ML computation.
        data_ready=read(EXP/'records/READY.json')
        data_ready['settings']=read(SETTINGS)
        data_ready['reused_data_preparation_job']='285047'
        data_ready['two_gpu_revision_activated_at']=now()
        write(EXP/'records/READY.json',data_ready)
        state['stage']='TRAINING_PIPELINE'
        state.pop('paused_by_stop_file',None)
        write(STATE,state)
        journal.update(stage='ARMED',activated_at=now(),
            new_deployment_sha256=sha(EXP/'records/deployment_sha256.json'),frozen_files=len(manifest))
        write(EXP/'records/two_gpu_migration.json',journal)
        event('two_gpu_migration_armed',cpu_test_job_id=test_id,archive=journal['archive'],
              gpu_count=2,global_batch=64,steps=40000,formal_replacement_requires_fresh_smoke=True)
        (EXP/'STOP').unlink()


if __name__=='__main__':
    main()
