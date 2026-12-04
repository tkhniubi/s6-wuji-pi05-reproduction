"""Verify partial-upload handling and duplicate-submission protection with temporary fixtures."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from common import EXP,read,write,snapshot,require_slurm
import controller


def main():
    require_slurm()
    with tempfile.TemporaryDirectory(prefix='s6-300-test-') as tmp:
        data=Path(tmp)/'data'
        assert snapshot(data)['reason']=='directory_missing'
        (data/'meta').mkdir(parents=True)
        assert not snapshot(data)['ready_candidate']
        info=dict(total_episodes=300,chunks_size=1000,
                  data_path='parquet/{episode_index:06d}.parquet',
                  video_path='video/{video_key}/{episode_index:06d}.mp4',
                  features={k:{'dtype':'video'} for k in ['a','b','c']})
        write(data/'meta/info.json',info)
        (data/'meta/episodes.jsonl').write_text('\n'.join(json.dumps({'episode_index':i}) for i in range(300)))
        for name in ['meta/episodes_stats.jsonl','meta/tasks.jsonl','selection.json','merge_report.json']:
            (data/name).write_text('{}')
        assert not snapshot(data)['ready_candidate']
        for i in range(300):
            for name in [f'parquet/{i:06d}.parquet',*[f'video/{k}/{i:06d}.mp4' for k in ['a','b','c']]]:
                path=data/name
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(b'fixture')
        first=snapshot(data)
        assert first['ready_candidate'] and first==snapshot(data)
        changed=data/'video/a/000000.mp4'
        st=changed.stat()
        os.utime(changed,ns=(st.st_atime_ns,st.st_mtime_ns+1000000))
        assert snapshot(data)!=first
        changed.write_bytes(b'')
        assert not snapshot(data)['ready_candidate']
        # Existing job IDs and unresolved submission intents must never cause a second sbatch.
        with patch.object(controller,'command',side_effect=AssertionError('must not submit')):
            controller.submit({'jobs':{'act_formal':{'job_id':'123'}}},'act_formal','act.sbatch')
            try:
                controller.submit({'jobs':{},'submission_intents':{'act_formal':'pending'}},'act_formal','act.sbatch')
            except RuntimeError as error:
                assert 'Ambiguous prior submission' in str(error)
            else:
                raise AssertionError('Ambiguous submission not blocked')
        # A failed Slurm job is not allowed to trigger dependent work.
        try:
            controller.require_success('prepare',{'prepare':'FAILED'},{'jobs':{}})
        except RuntimeError:
            pass
        else:
            raise AssertionError('Failed prerequisite accepted')
    from test_two_gpu_migration import check_replacement_guards
    assert check_replacement_guards()
    write(EXP/'records/control_test.json',dict(status='PASS',partial_upload_rejected=True,
          mutations_detected=True,duplicate_submission_prevented=True,failed_dependency_rejected=True,
          replacement_guards_passed=True))


if __name__=='__main__':
    main()
