"""Exercise the job replacement gate without issuing any real Slurm mutation."""
import copy
from unittest.mock import patch
import controller
from preflight_contract import verify_smoke_report


def check_replacement_guards():
    fixture=dict(jobs={},superseded_four_gpu_jobs={'act_formal':{'job_id':'123'}},
        migration=dict(id='two_gpu_20261102',held_formal_jobs={'act':'123'},replacements={}))
    def raw(status='PENDING',name='TKH_s6_300_act_formal',reason='JobHeldUser',runtime='00:00:00'):
        return (f'JobId=123 JobName={name} Comment=TKH:s6:300-20261101:act '
                f'TresPerNode=gres:gpu:4 JobState={status} Reason={reason} RunTime={runtime}')
    calls=[]
    answers=[raw(),'',raw('CANCELLED')]
    def fake_command(argv,**kwargs):
        calls.append(argv)
        return answers.pop(0)
    state=copy.deepcopy(fixture)
    with patch.object(controller,'verify_smoke_report'),patch.object(controller,'write'),patch.object(controller,'event'),patch.object(controller,'command',side_effect=fake_command):
        assert controller.retire_previous_formal(state,'act')
        assert calls==[
            [controller.SLURM+'scontrol','show','job','123','--oneliner'],
            [controller.SLURM+'scancel','123'],
            [controller.SLURM+'scontrol','show','job','123','--oneliner']]
        calls.clear()
        assert controller.retire_previous_formal(state,'act') and not calls
    for response in [raw('RUNNING',runtime='00:02:00'),raw(name='Someone_elses_job'),raw(reason='Priority')]:
        with patch.object(controller,'verify_smoke_report'),patch.object(controller,'command',return_value=response) as cmd:
            try:
                controller.retire_previous_formal(copy.deepcopy(fixture),'act')
            except AssertionError:
                pass
            else:
                raise AssertionError('Unsafe old-job replacement was not blocked')
            assert len(cmd.call_args_list)==1  # Query only; no scancel.
    with patch.object(controller,'verify_smoke_report',side_effect=AssertionError('stale smoke')),patch.object(controller,'command') as cmd:
        try:
            controller.retire_previous_formal(copy.deepcopy(fixture),'act')
        except AssertionError:
            pass
        else:
            raise AssertionError('Stale smoke report accepted')
        cmd.assert_not_called()
    import preflight_contract
    def read_report(path):
        if str(path).endswith('settings.json'):
            return {'gpus_per_job':2,'global_batch':64}
        return dict(status='PASS',world_size=4,global_batch=64,completed_steps=100,resume_from=50,
                    source_manifest_sha256='old')
    with patch.object(preflight_contract,'read',side_effect=read_report),patch.object(preflight_contract,'sha',return_value='old'):
        try:
            verify_smoke_report('act')
        except AssertionError:
            pass
        else:
            raise AssertionError('Four-rank smoke accepted for two-rank deployment')
    return True
