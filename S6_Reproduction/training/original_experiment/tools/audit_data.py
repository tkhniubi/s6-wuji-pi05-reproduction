"""Full provenance/hash checks and preserved-case split; run only in a CPU Slurm job."""
import json
import os
from collections import Counter
from pathlib import Path
from common import ROOT, EXP, SETTINGS, read, write, sha, snapshot, require_slurm, event


def main():
    require_slurm()
    import numpy as np
    import pyarrow.parquet as pq
    cfg = read(SETTINGS)
    data = Path(cfg['dataset_root'])
    before = snapshot(data)
    assert before['ready_candidate'], before
    info = read(data / 'meta/info.json')
    old_data = ROOT / 'datasets/lerobot/local/s6_sorting_20261026_141506'
    old_info = read(old_data / 'meta/info.json')
    assert info['codebase_version'] == 'v2.1' and info['fps'] == 30
    assert info['robot_type'] == old_info['robot_type']
    for key in ['observation.state', 'action']:
        assert info['features'][key] == old_info['features'][key], ('Changed joint contract', key)
    cameras = [k for k,v in info['features'].items() if v['dtype'] == 'video']
    assert set(cameras) == {k for k,v in old_info['features'].items() if v['dtype'] == 'video'}
    for key in cameras:
        assert info['features'][key]['shape'] == old_info['features'][key]['shape'], key
    tasks = [json.loads(s) for s in (data / 'meta/tasks.jsonl').read_text().splitlines() if s]
    old_tasks = [json.loads(s) for s in (old_data / 'meta/tasks.jsonl').read_text().splitlines() if s]
    assert tasks == old_tasks, 'Task prompt changed: review new task semantics before training.'
    selection, merge = read(data / 'selection.json'), read(data / 'merge_report.json')
    assert merge['status'] == 'PASS'
    assert len(selection['sources']) == len(merge['sources']) == cfg['expected_episodes']
    selected = {s['raw']: s for s in selection['sources']}
    assert len(selected) == cfg['expected_episodes'], 'Duplicate raw sources'
    eps = {r['episode_index']:r for r in map(json.loads, (data/'meta/episodes.jsonl').read_text().splitlines())}
    assert set(eps) == set(range(cfg['expected_episodes']))
    ep_stats=[json.loads(s) for s in (data/'meta/episodes_stats.jsonl').read_text().splitlines() if s]
    assert len(ep_stats)==300 and {r['episode_index'] for r in ep_stats}==set(range(300))
    old = read(ROOT / 'config/s6_split_v1.json')
    old_by_hash = {r['source_manifest_sha256']:r for r in old['episodes']}
    old_selection = read(old_data / 'selection.json')
    same_campaign = selection.get('campaign') == old_selection.get('campaign')
    old_by_case = {r['case_id']:r for r in old['episodes']} if same_campaign else {}
    hashes, rows, seen_old = {}, [], set()
    for rec in sorted(merge['sources'], key=lambda x:x['output_episode_index']):
        i = rec['output_episode_index']
        source = selected[rec['raw']]
        frames = rec['frames']
        assert frames == eps[i]['length'] and frames >= 100
        values = dict(episode_index=i, episode_chunk=i//info['chunks_size'])
        parquet_name = info['data_path'].format(**values)
        actual_sha = sha(data / parquet_name)
        assert actual_sha == rec['output_parquet_sha256'], ('Parquet checksum', i)
        hashes[parquet_name] = actual_sha
        table = pq.read_table(data / parquet_name)
        assert len(table) == frames
        assert table['frame_index'].to_pylist() == list(range(frames))
        assert set(table['episode_index'].to_pylist()) == {i}
        assert set(table['task_index'].to_pylist()) == {tasks[0]['task_index']}
        assert np.max(np.abs(np.asarray(table['timestamp'].to_pylist())-np.arange(frames)/30)) < 1e-3
        for key in ['observation.state','action']:
            a = np.asarray(table[key].to_pylist(), dtype=np.float32)
            assert a.shape == (frames,54) and np.isfinite(a).all()
        for key in cameras:
            name = info['video_path'].format(video_key=key, **values)
            actual_sha = sha(data / name)
            assert actual_sha == rec['video_sha256'][key], ('Video checksum', i, key)
            hashes[name] = actual_sha
        previous = old_by_hash.get(source['manifest_sha256'])
        if previous is not None:
            seen_old.add(previous['episode_index'])
        case_previous = old_by_case.get(source['case_id'])
        if previous and case_previous:
            assert previous['split'] == case_previous['split']
        prior = previous or case_previous
        scene_field=next((k for k in ['scene_id','scene_seed','case_id'] if source.get(k) is not None),'case_id')
        scene_key=scene_field+':'+str(source[scene_field])
        rows.append(dict(episode_index=i, case_id=source['case_id'], scene_key=scene_key, profile=source['profile'],
                         raw_source=source['raw'], source_manifest_sha256=source['manifest_sha256'],
                         frames=frames, reused=rec.get('reused',False), video_sha256=rec['video_sha256'],
                         parquet_sha256=rec['output_parquet_sha256'],
                         split=prior['split'] if prior else 'train'))
        if (i+1)%25 == 0:
            event('audit_progress', episodes=i+1)
    assert seen_old == set(range(123)), 'Cumulative dataset is missing/replacing earlier recordings; review before proceeding.'
    assert len({r['case_id'] for r in rows}) == len(rows), 'Multiple trajectories per case: grouped split needs review.'
    assert len({r['source_manifest_sha256'] for r in rows}) == len(rows), 'Duplicate recordings'
    assert len({tuple(sorted(r['video_sha256'].items())) for r in rows}) == len(rows), 'Duplicate RGB triplets'
    train = [r['episode_index'] for r in rows if r['split']=='train']
    val = [r['episode_index'] for r in rows if r['split']=='val']
    assert len(train) == 280 and len(val) == cfg['validation_episodes'] == 20, 'Cannot preserve split and requested counts'
    assert {r['case_id'] for r in rows if r['split']=='train'}.isdisjoint(
        {r['case_id'] for r in rows if r['split']=='val'})
    assert {r['scene_key'] for r in rows if r['split']=='train'}.isdisjoint(
        {r['scene_key'] for r in rows if r['split']=='val'}), 'Same scene crosses split; review grouped assignment.'
    # Any identical camera stream crossing train/val signals potential duplicated footage.
    for key in cameras:
        assert {r['video_sha256'][key] for r in rows if r['split']=='train'}.isdisjoint(
            {r['video_sha256'][key] for r in rows if r['split']=='val'}), ('Cross-split video reuse',key)
    assert sum(r['frames'] for r in rows) == info['total_frames'] == merge['frames']
    for name in ['meta/info.json','meta/episodes.jsonl','meta/episodes_stats.jsonl','meta/tasks.jsonl','selection.json','merge_report.json']:
        hashes[name] = sha(data/name)
    after = snapshot(data)
    assert before == after, 'Dataset changed while checking'
    split = dict(schema='s6_case_split.v2', seed=cfg['seed'], dataset_id='local/'+data.name,
                 dataset_root=str(data), train=train, val=val, episodes=rows,
                 previous_split_sha256=sha(ROOT/'config/s6_split_v1.json'),
                 selection_method='Preserve previous 103/20 cases; all additional 177 unique cases train',
                 metadata_sha256={n:h for n,h in hashes.items() if n.endswith('.json') or n.endswith('.jsonl')},
                 counts={s:dict(episodes=sum(r['split']==s for r in rows),
                                frames=sum(r['frames'] for r in rows if r['split']==s),
                                profiles=dict(Counter(r['profile'] for r in rows if r['split']==s))) for s in ['train','val']})
    destination=EXP/'config/split.json'
    if destination.exists():
        assert read(destination)==split, 'Refusing to overwrite a different frozen split'
    write(destination,split)
    write(EXP/'records/dataset_sha256.json',hashes)
    write(EXP/'records/data_audit.json',dict(status='PASS',job_id=os.environ['SLURM_JOB_ID'],
          snapshot=after,files=len(hashes),split_sha256=sha(destination),counts=split['counts'],
          old_episodes_matched=len(seen_old),global_batch=cfg['global_batch'],
          sample_exposures=cfg['global_batch']*cfg['steps'],
          effective_epochs=cfg['global_batch']*cfg['steps']/split['counts']['train']['frames']))
    event('audit_pass', counts=split['counts'])


if __name__=='__main__':
    main()
