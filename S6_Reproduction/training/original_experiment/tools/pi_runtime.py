"""Register only the new experiment; never mutate the historical OpenPI installation."""
import dataclasses
import json
import os
from pathlib import Path
from common import ROOT, EXP, SETTINGS, read, sha, require_slurm


def read_split(path, dataset_root):
    split = read(path)
    assert Path(dataset_root).resolve()==Path(split['dataset_root']).resolve()
    train,val = split['train'],split['val']
    assert len(set(train))==len(train)==280 and len(set(val))==len(val)==20
    assert set(train).isdisjoint(val) and set(train)|set(val)==set(range(300))
    for name,expected in split['metadata_sha256'].items():
        assert sha(Path(dataset_root)/name)==expected, ('Dataset changed',name)
    return split


def install():
    require_slurm()
    from openpi.training import config, s6_data, s6_validation
    settings=read(SETTINGS)
    base=config.get_config('pi05_s6_right27_v1')
    data=dataclasses.replace(base.data,repo_id='local/s6_sorting_300_20261101',
        base_config=dataclasses.replace(base.data.base_config,dataset_root=settings['dataset_root'],
            episode_split_path=str(EXP/'config/split.json')))
    new=dataclasses.replace(base,name='pi05_s6_300_v1',data=data,seed=settings['seed'],
        batch_size=settings['global_batch'],num_train_steps=settings['steps'],fsdp_devices=settings['gpus_per_job'],
        assets_base_dir=str(EXP/'pi05/assets'),checkpoint_base_dir=str(EXP/'pi05/checkpoints'),
        lr_schedule=dataclasses.replace(base.lr_schedule,warmup_steps=2000,decay_steps=settings['steps']))
    config._CONFIGS_DICT[new.name]=new
    s6_data.read_split=read_split
    s6_validation.read_split=read_split
    return new
