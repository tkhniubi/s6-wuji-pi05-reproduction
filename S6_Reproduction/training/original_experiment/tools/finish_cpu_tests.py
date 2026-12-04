from common import EXP,SETTINGS,read,write,require_slurm
require_slurm()
reports={name:read(EXP/f'records/{name}.json') for name in ['ddp_core_test','control_test','pi05_config_test']}
assert all(r['status']=='PASS' for r in reports.values())
assert reports['ddp_core_test']['world_size']==reports['pi05_config_test']['fsdp_devices']==read(SETTINGS)['gpus_per_job']
write(EXP/'records/cpu_tests.json',dict(status='PASS',reports=reports,
      limitation='CPU/Gloo and config tests only. Real configured-GPU smoke/resume must still pass before formal training.'))
print('PASS: CPU/Gloo controller and OpenPI config tests',flush=True)
