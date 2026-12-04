"""Freeze reviewed source after CPU checks; active migration uses its own guarded entry."""
from pathlib import Path
from common import ROOT,EXP,SETTINGS,read,write,sha,event


def freeze_deployment():
    settings=read(SETTINGS)
    assert (settings['steps'],settings['global_batch'],settings['validation_episodes'],settings['gpus_per_job'])==(40000,64,20,2)
    settings['automatic_submission_enabled']=True
    write(SETTINGS,settings)
    files=[]
    for folder in ['tools','act/tools','pi05/tools','config']:
        files.extend(p for p in (EXP/folder).iterdir() if p.is_file() and p.suffix in ['.py','.json','.sh','.sbatch'])
    files.extend((ROOT/'code/wuji-openpi/src/openpi').rglob('*.py'))
    files.extend((ROOT/'experiments/act/code/lerobot/lerobot/common/policies').rglob('*.py'))
    for name in ['config/batch-env.sh','config/tkh-env.sh','config/tkh-shell.py','config/submit_tkh_job.py',
                 'config/s6_split_v1.json','code/wuji-openpi/uv.lock','experiments/act/uv.lock',
                 'experiments/act/config/act-env.sh','experiments/act/records/environment.json']:
        files.append(ROOT/name)
    # The eventual split is created only after receipt. Its SHA is frozen by data_audit, not here.
    files=[p for p in files if p!=EXP/'config/split.json']
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}
    write(EXP/'records/deployment_sha256.json',manifest)
    event('pipeline_armed',file_count=len(manifest),settings=settings,
          note='No training submitted here. Data and GPU smoke gates still required.')

    return manifest


def main():
    assert read(EXP/"records/cpu_tests.json")["status"]=="PASS"
    state=EXP/"records/state.json"
    if state.exists():
        assert not read(state)["jobs"], "Use activate_two_gpu.py for the reviewed held-job migration"
    freeze_deployment()


if __name__=="__main__":
    main()
