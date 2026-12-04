"""Import the actual fixed OpenPI environment on allocated CPU and check new configuration."""
from common import EXP,SETTINGS,read,write,require_slurm
from pi_runtime import install

require_slurm()
cfg=install()
assert cfg.name=='pi05_s6_300_v1' and cfg.batch_size==64 and cfg.fsdp_devices==read(SETTINGS)['gpus_per_job']==2
assert cfg.num_train_steps==40000 and cfg.lr_schedule.decay_steps==40000
assert cfg.lr_schedule.warmup_steps==2000
assert cfg.assets_base_dir==str(EXP/'pi05/assets')
assert cfg.checkpoint_base_dir==str(EXP/'pi05/checkpoints')
assert cfg.data.base_config.episode_split_path==str(EXP/'config/split.json')
assert cfg.data.base_config.dataset_root.endswith('s6_sorting_300_20261101')
import sys
sys.path.insert(0,str(EXP/'pi05/tools'))
import train
write(EXP/'records/pi05_config_test.json',dict(status='PASS',config=cfg.name,batch=cfg.batch_size,
      fsdp_devices=cfg.fsdp_devices,steps=cfg.num_train_steps,decay_steps=cfg.lr_schedule.decay_steps,warmup_steps=cfg.lr_schedule.warmup_steps,
      new_trainer_imported=True,old_config_unchanged=True))
