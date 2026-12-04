#!/usr/bin/env python3
"""Relocate the original 300-episode, 280/20, two-GPU recipe without changing data."""
import argparse,dataclasses,hashlib,json,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
C=B/'model/code/wuji-openpi'
sys.path[:0]=[str(C/'src'),str(C/'scripts')]
p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','train']);p.add_argument('--init-params',type=Path);p.add_argument('--exp-name',default='s6_reproduction');p.add_argument('--output',type=Path,default=B/'runs/training');a=p.parse_args()
D=B/'data/lerobot/local/s6_sorting_300_20261101'
def read_split(path,dataset_root):
 s=json.loads(Path(path).read_text());assert Path(dataset_root).resolve()==D.resolve()
 assert len(s['train'])==len(set(s['train']))==280 and len(s['val'])==len(set(s['val']))==20
 assert set(s['train']).isdisjoint(s['val']) and set(s['train'])|set(s['val'])==set(range(300))
 for n,h in s['metadata_sha256'].items():assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n
 s['dataset_root']=str(D);return s
split=B/'model/configs/training_split.json';read_split(split,D)
if a.mode=='check':
 print('PASS: frozen 280/20 split and metadata hashes; no model training performed');raise SystemExit(0)
if a.init_params is None or not a.init_params.is_dir():p.error('--init-params must point to local original pi05_base/params (or explicitly choose bundled fine-tuned params)')
from openpi.training import config,s6_data,s6_validation,weight_loaders
s6_data.read_split=read_split;s6_validation.read_split=read_split
settings=json.loads((B/'model/configs/training_settings.json').read_text());base=config.get_config('pi05_s6_right27_v1')
data=dataclasses.replace(base.data,assets=dataclasses.replace(base.data.assets,assets_dir=str(B/'model/checkpoints/final40000/assets')),repo_id='local/s6_sorting_300_20261101',base_config=dataclasses.replace(base.data.base_config,dataset_root=str(D),episode_split_path=str(split)))
cfg=dataclasses.replace(base,name='pi05_s6_300_v1',exp_name=a.exp_name,data=data,seed=settings['seed'],batch_size=64,num_train_steps=40000,fsdp_devices=2,assets_base_dir=str(B/'model/checkpoints/final40000/assets'),checkpoint_base_dir=str(a.output.resolve()),weight_loader=weight_loaders.CheckpointWeightLoader(str(a.init_params.resolve())),lr_schedule=dataclasses.replace(base.lr_schedule,warmup_steps=2000,decay_steps=40000),eval_interval=500,save_interval=500)
config._CONFIGS_DICT[cfg.name]=cfg
import train
train.main(cfg)
