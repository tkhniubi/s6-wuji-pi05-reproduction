"""Gate an allocated job on data readiness and fixed deployment files."""
import argparse
import json
from pathlib import Path
from common import ROOT,EXP,SETTINGS,read,write,sha,snapshot,require_slurm


def verify_deployment():
    manifest=read(EXP/'records/deployment_sha256.json')
    for name,expected in manifest.items():
        assert sha(ROOT/name)==expected, ('Deployed file changed',name)


def ready():
    verify_deployment()
    audit=read(EXP/'records/data_audit.json')
    assert audit['status']=='PASS'
    assert snapshot(Path(read(SETTINGS)['dataset_root']))==audit['snapshot'], 'Dataset changed after verification'
    assert sha(EXP/'config/split.json')==audit['split_sha256']
    act_report=read(EXP/'records/act_data_preparation.json')
    pi_report=read(EXP/'records/pi05_data_check_after_norm.json')
    assert act_report['status']==pi_report['status']=='PASS'
    assert act_report['split_sha256']==pi_report['split_sha256']==audit['split_sha256']
    assert act_report['norm_sha256']==sha(EXP/'act/assets/norm_stats.json')


def verify_smoke_report(model):
    cfg=read(SETTINGS)
    report=read(EXP/f'records/{model}_smoke_PASS.json')
    assert report['status']=='PASS'
    assert report['world_size']==cfg['gpus_per_job']
    assert report['global_batch']==cfg['global_batch']
    assert report['completed_steps']==100 and report['resume_from']==50
    assert report['source_manifest_sha256']==sha(EXP/'records/deployment_sha256.json')
    return report


def main():
    require_slurm()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['ready','smoke','formal'])
    p.add_argument('--model',choices=['pi05','act'])
    a=p.parse_args()
    ready()
    if a.mode=='ready':
        write(EXP/'records/READY.json',dict(status='PASS',split_sha256=sha(EXP/'config/split.json'),
              settings=read(SETTINGS),data_audit=read(EXP/'records/data_audit.json')))
    elif a.mode=='smoke':
        model=a.model
        if model=='act':
            run=EXP/'act/runs/smoke'
            summary=read(run/'summary.json')
            assert summary['completed_steps']==100 and summary['world_size']==read(SETTINGS)['gpus_per_job']
            settings=read(run/'config.json')
            assert settings['global_batch']==read(SETTINGS)['global_batch']
            assert settings['local_batch']==settings['global_batch']//read(SETTINGS)['gpus_per_job']
            resume=read(run/'resume_check_step50.json')
            assert resume['status']=='PASS' and len(resume['ranks'])==read(SETTINGS)['gpus_per_job']
            final_resume=read(run/'resume_check_step100.json')
            assert final_resume['status']=='PASS' and len(final_resume['ranks'])==read(SETTINGS)['gpus_per_job']
            events=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
            assert any(e['event']=='batch_sharding_check' and e['status']=='PASS' for e in events)
            assert any(e['event']=='replica_check' and e['step']==100 and e['status']=='PASS' for e in events)
        else:
            run=EXP/'pi05/checkpoints/pi05_s6_300_v1/smoke'
            gpu=read(run/'gpu_runtime.json')
            assert gpu['gpu_count']==gpu['fsdp_devices']==read(SETTINGS)['gpus_per_job']
            assert gpu['global_batch']==read(SETTINGS)['global_batch'] and gpu['process_count']==1
            events=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
            assert any(e['event']=='resume_consistency' and e['completed_steps']==50 and e['status']=='PASS' for e in events)
            assert any(e['event']=='optimizer_state' and e['resuming'] and e['completed_steps']==50 for e in events)
            assert any(e['event']=='validation' and e['completed_steps']==100 for e in events)
            assert (run/'100').is_dir()
            assert (run/'best'/str(read(run/'best_validation.json')['completed_steps'])).is_dir()
        write(EXP/f'records/{model}_smoke_PASS.json',dict(status='PASS',model=model,
              completed_steps=100,resume_from=50,global_batch=read(SETTINGS)['global_batch'],world_size=read(SETTINGS)['gpus_per_job'],
              source_manifest_sha256=sha(EXP/'records/deployment_sha256.json')))
    else:
        verify_smoke_report(a.model)
    print('PASS '+a.mode+' '+str(a.model),flush=True)


if __name__=='__main__':
    main()
