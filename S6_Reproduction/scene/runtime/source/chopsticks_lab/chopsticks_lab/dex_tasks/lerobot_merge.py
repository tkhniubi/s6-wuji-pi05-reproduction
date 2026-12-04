"""Lossless episode assembly for our pinned, per-episode LeRobot v2.1 export.

Only integer dataset indices are rewritten. RGB videos are copied byte-for-byte;
state/action/timestamps and per-episode image statistics retain their source values.
No source dataset, raw recording, or model normalization assets are modified.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

LEROBOT_COMMIT = '0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
PIPELINE_FILES = (
    'scripts/teleop/export_dex_dataset.py',
    'scripts/teleop/export_dex_lerobot.py',
    'source/chopsticks_lab/chopsticks_lab/dex_tasks/dataset.py',
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def source_key(row):
    return (row['case_id'], row['profile'], str(Path(row['raw']).resolve()), row['manifest_sha256'])


def checked_path(root, template, episode, chunks_size, video_key=None):
    path = (root / template.format(episode_index=episode, episode_chunk=episode // chunks_size,
                                  video_key=video_key)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('dataset path escapes its root')
    return path


def read_export(root):
    root = Path(root).resolve()
    report = read_json(root / 'export_report.json')
    info = read_json(root / 'meta/info.json')
    episodes = read_jsonl(root / 'meta/episodes.jsonl')
    if (report.get('status') != 'PASS_OFFICIAL_WRITER_AND_LOADER'
            or report.get('lerobot_commit') != LEROBOT_COMMIT
            or report.get('data_quality') != 'OPERATOR_LABELED'
            or info.get('codebase_version') != 'v2.1' or info.get('fps') != 30):
        raise ValueError(f'incompatible or incomplete source dataset: {root}')
    count = info['total_episodes']
    if (report['episodes'] != count or len(episodes) != count
            or len(report['raw_sources']) != count
            or [e['episode_index'] for e in episodes] != list(range(count))
            or report['frames'] != info['total_frames']
            or sum(e['length'] for e in episodes) != info['total_frames']):
        raise ValueError(f'source episode/frame indices are inconsistent: {root}')
    if info['splits'] != {'train': f'0:{count}'}:
        raise ValueError('this assembler requires a single training split; never mix a held-out split')
    for ep in episodes:
        paths = [checked_path(root, info['data_path'], ep['episode_index'], info['chunks_size'])]
        paths.extend(checked_path(root, info['video_path'], ep['episode_index'], info['chunks_size'], key)
                     for key, feature in info['features'].items() if feature['dtype'] == 'video')
        if any(not path.is_file() or path.stat().st_size == 0 for path in paths):
            raise ValueError(f'source export has missing/empty files: {root}')
    return dict(root=root, report=report, info=info, episodes=episodes)


def reusable_episodes(run_root, campaign, pipeline_hashes):
    """Require a completed export and the exact alignment/encoding implementation."""
    run_root = Path(run_root).resolve()
    run = read_json(run_root / 'run_report.json')
    selection_path = run_root / 'selection.json'
    selection = read_json(selection_path)
    if run.get('status') != 'PASS' or Path(selection['campaign']).resolve() != campaign.resolve():
        raise ValueError('export is incomplete or belongs to another campaign')
    if any(run.get('source_sha256', {}).get(p) != h for p, h in pipeline_hashes.items()):
        raise ValueError('alignment/encoding implementation changed; reuse requires an explicit migration')
    root = Path(run['lerobot_directory']).resolve()
    if not root.is_relative_to(run_root):
        raise ValueError('completed dataset is outside its export run')
    source = read_export(root)
    if (run['episodes'] != selection['episodes'] or run['episodes'] != source['report']['episodes']
            or run['frames'] != source['report']['frames']
            or read_json(root / 'selection.json') != selection
            or [r['raw'] for r in selection['sources']] != source['report']['raw_sources']):
        raise ValueError('completed export provenance does not match its dataset')
    rows = selection['sources']
    if len({source_key(row) for row in rows}) != len(rows):
        raise ValueError('duplicate source identity in completed export')
    return {source_key(row): dict(dataset=str(root), episode_index=index,
                                 raw=row['raw'], frames=source['episodes'][index]['length'],
                                 reused=True, run_root=str(run_root))
            for index, row in enumerate(rows)}


def reusable_numpy(run_root, campaign, pipeline_hashes):
    """Recover completed alignment stages even when later video encoding stopped."""
    import numpy as np
    root = Path(run_root).resolve()
    run = read_json(root / 'run_report.json')
    selection = read_json(root / 'selection.json')
    if Path(selection['campaign']).resolve() != campaign.resolve():
        raise ValueError('intermediate export belongs to another campaign')
    if any(run.get('source_sha256', {}).get(p) != h for p, h in pipeline_hashes.items()):
        raise ValueError('intermediate alignment/encoding implementation changed')
    done = {s['name'] for s in run.get('stages', []) if s.get('returncode') == 0}
    result = {}
    for row in selection['sources']:
        label = row['profile'] + '_' + row['case_id']
        if 'numpy_' + label not in done:
            continue
        path = root / 'numpy' / label
        meta_path = path / 'dataset.json'
        if not meta_path.is_file():
            continue
        meta = read_json(meta_path)
        if (meta.get('schema') != 'dex_numpy_dataset.v1' or meta.get('fps') != 30
                or meta.get('source') != row['raw']
                or meta.get('source_manifest_sha256') != row['manifest_sha256']
                or meta.get('data_quality') != 'OPERATOR_LABELED' or len(meta['episodes']) != 1
                or meta.get('action_target_offset_physics_steps') != 7):
            raise ValueError(f'intermediate metadata mismatch: {path}')
        episode = meta['episodes'][0]
        ep = (path / episode['directory']).resolve()
        if not ep.is_relative_to(path.resolve()) or episode.get('label') != 'success':
            raise ValueError('invalid intermediate episode')
        n = episode['frames']
        hashes = {'dataset.json': sha256(meta_path)}
        for key in ('state', 'actions', 'steps'):
            file = ep / (key + '.npy')
            array = np.load(file, mmap_mode='r', allow_pickle=False)
            if array.shape != ((n,) if key == 'steps' else (n, 54)) or not np.isfinite(array).all():
                raise ValueError(f'incomplete intermediate array: {file}')
            if key == 'steps' and n > 1 and not np.all(np.diff(array) == 8):
                raise ValueError('intermediate frames are not continuous')
            hashes[str(file.relative_to(path))] = sha256(file)
        # The writer re-reads native RGB from raw data; no need to duplicate the
        # large letterboxed NumPy image arrays when recovering this stage.
        result[source_key(row)] = dict(path=str(path), frames=n, sha256=hashes)
    return result


def merge_exports(plan, output, repo_id):
    """Merge the ordered, accepted episode selection; validate with the real loader."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from lerobot.common.datasets.compute_stats import get_feature_stats
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.common.datasets.utils import serialize_dict

    output = Path(output).resolve()
    rows = plan['episodes']
    if not rows or len({(r['dataset'], r['episode_index']) for r in rows}) != len(rows):
        raise ValueError('merge selection is empty or contains duplicate episodes')
    if len({r['raw'] for r in rows}) != len(rows):
        raise ValueError('one raw recording occurs more than once')
    if list(output.parts[-2:]) != repo_id.split('/'):
        raise ValueError('output must preserve namespace/name')
    sources = {r['dataset']: read_export(r['dataset']) for r in rows}
    base = next(iter(sources.values()))
    video_keys = [k for k, v in base['info']['features'].items() if v['dtype'] == 'video']
    if len(video_keys) != 3 or base['info']['features']['action']['shape'] != [54]:
        raise ValueError('expected the three RGB / 54D export contract')
    for source in sources.values():
        if output == source['root'] or output.is_relative_to(source['root']):
            raise ValueError('output must be separate from all source datasets')
        for key in ('features', 'fps', 'codebase_version', 'robot_type'):
            if source['info'][key] != base['info'][key]:
                raise ValueError(f'incompatible {key}: {source["root"]}')
        for key in ('joint_names', 'joint_limits_rad', 'codec', 'crf', 'gop',
                    'images', 'depth_exported', 'privileged_exported'):
            if source['report'][key] != base['report'][key]:
                raise ValueError(f'incompatible {key}: {source["root"]}')
        source['tasks'] = {r['task_index']: r['task'] for r in read_jsonl(source['root'] / 'meta/tasks.jsonl')}
        source['stats'] = {r['episode_index']: r['stats']
                           for r in read_jsonl(source['root'] / 'meta/episodes_stats.jsonl')}
        source['alignment'] = defaultdict(list)
        wanted = {r['episode_index'] for r in rows if r['dataset'] == str(source['root'])}
        with (source['root'] / 'source_alignment.jsonl').open() as stream:
            for line in stream:
                item = json.loads(line)
                if item['episode_index'] in wanted:
                    source['alignment'][item['episode_index']].append(item)

    output.mkdir(parents=True, exist_ok=False)
    (output / 'meta').mkdir()
    new_info = deepcopy(base['info'])
    chunks = new_info['chunks_size']
    tasks, task_ids, episodes, all_stats, provenance = [], {}, [], [], []
    offset = 0
    checks = []
    with (output / 'source_alignment.jsonl').open('w') as alignment_out:
        for new_id, row in enumerate(rows):
            source = sources[row['dataset']]
            old_id = row['episode_index']
            if source['report']['raw_sources'][old_id] != row['raw']:
                raise ValueError('source episode points to another raw recording')
            ep = source['episodes'][old_id]
            length = ep['length']
            old_path = checked_path(source['root'], source['info']['data_path'], old_id,
                                    source['info']['chunks_size'])
            table = pq.read_table(old_path)
            if (len(table) != length or not np.all(table['episode_index'].to_numpy() == old_id)
                    or not np.array_equal(table['frame_index'].to_numpy(), np.arange(length))
                    or not np.allclose(table['timestamp'].to_numpy(), np.arange(length) / 30, atol=1e-4)):
                raise ValueError('source table length/index/timestamps are inconsistent')
            new_tasks = []
            for old_task in table['task_index'].to_pylist():
                task = source['tasks'][old_task]
                if task not in task_ids:
                    task_ids[task] = len(tasks)
                    tasks.append(dict(task_index=len(tasks), task=task))
                new_tasks.append(task_ids[task])
            indices = dict(index=np.arange(offset, offset + length, dtype=np.int64),
                           episode_index=np.full(length, new_id, dtype=np.int64),
                           task_index=np.asarray(new_tasks, dtype=np.int64))
            rewritten = table
            stats = deepcopy(source['stats'][old_id])
            for name, values in indices.items():
                rewritten = rewritten.set_column(rewritten.schema.get_field_index(name),
                                                  rewritten.schema.field(name), pa.array(values))
                stats[name] = serialize_dict(get_feature_stats(values, axis=0, keepdims=True))
            new_path = checked_path(output, new_info['data_path'], new_id, chunks)
            new_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(rewritten, new_path)
            reloaded = pq.read_table(new_path)
            for name in table.column_names:
                if name not in indices and not reloaded[name].equals(table[name]):
                    raise ValueError(f'non-index field changed during merge: {name}')
            hashes = {}
            for key in video_keys:
                old_video = checked_path(source['root'], source['info']['video_path'], old_id,
                                         source['info']['chunks_size'], key)
                new_video = checked_path(output, new_info['video_path'], new_id, chunks, key)
                new_video.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256(old_video)
                shutil.copyfile(old_video, new_video)
                if sha256(new_video) != digest:
                    raise ValueError('video bytes changed while copying')
                hashes[key] = digest
            aligned = source['alignment'].pop(old_id)
            if len(aligned) != length:
                raise ValueError('source alignment length differs from episode')
            for frame_id, item in enumerate(aligned):
                if item['frame_index'] != frame_id or item['source'] != row['raw']:
                    raise ValueError('source alignment identity/index mismatch')
                alignment_out.write(json.dumps(dict(item, episode_index=new_id)) + '\n')
            episodes.append(dict(ep, episode_index=new_id))
            all_stats.append(dict(episode_index=new_id, stats=stats))
            provenance.append(dict(row, output_episode_index=new_id, first_frame=offset,
                                   frames=length, source_parquet_sha256=sha256(old_path),
                                   output_parquet_sha256=sha256(new_path), video_sha256=hashes))
            checks.extend(offset + i for i in sorted({0, length // 2, length - 1}))
            offset += length
            print(f'Merge [{new_id + 1}/{len(rows)}] {"reused" if row["reused"] else "new"}: {Path(row["raw"]).name}', flush=True)

    new_info.update(total_episodes=len(rows), total_frames=offset, total_tasks=len(tasks),
                    total_videos=len(rows) * len(video_keys), total_chunks=(len(rows) + chunks - 1) // chunks,
                    splits={'train': f'0:{len(rows)}'})
    write_json(output / 'meta/info.json', new_info)
    write_jsonl(output / 'meta/tasks.jsonl', tasks)
    write_jsonl(output / 'meta/episodes.jsonl', episodes)
    write_jsonl(output / 'meta/episodes_stats.jsonl', all_stats)
    # v2.1 computes aggregate statistics from episodes_stats, including corrected indices.
    loaded = LeRobotDataset(repo_id, root=output, video_backend='pyav',
                            delta_timestamps={'action': [i / 30 for i in range(100)]})
    if len(loaded) != offset or loaded.meta.total_episodes != len(rows):
        raise ValueError('official loader length differs from merged metadata')
    for stats in loaded.meta.stats.values():
        if any(not np.isfinite(value).all() for value in stats.values()):
            raise ValueError('non-finite merged statistics')
    # Decode all three cameras at beginning/middle/end of every episode, and
    # confirm action chunks stop/pad at episode boundaries rather than cross them.
    checked = []
    for item in provenance:
        path = checked_path(output, new_info['data_path'], item['output_episode_index'], chunks)
        table = pq.read_table(path)
        q = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        actions = np.asarray(table['action'].to_pylist(), dtype=np.float32)
        for local_id in sorted({0, item['frames'] // 2, item['frames'] - 1}):
            index = item['first_frame'] + local_id
            sample = loaded[index]
            np.testing.assert_array_equal(sample['observation.state'].numpy(), q[local_id])
            expected = actions[np.minimum(np.arange(local_id, local_id + 100), len(actions) - 1)]
            np.testing.assert_array_equal(sample['action'].numpy(), expected)
            assert all(sample[key].shape == (3, 480, 848) and torch.isfinite(sample[key]).all()
                       for key in video_keys)
            checked.append(index)
    report = deepcopy(base['report'])
    report.update(status='PASS_OFFICIAL_WRITER_AND_LOADER', repo_id=repo_id, frames=offset,
                  episodes=len(rows), checked_frames=checked, action_shape=[100, 54],
                  raw_sources=[row['raw'] for row in rows], task_success_verified=False,
                  assembly='COPY_ENCODED_EPISODES_AND_REINDEX', model_norm_stats_recomputed=False)
    write_json(output / 'export_report.json', report)
    merge_report = dict(schema='dex_lerobot_merge.v1', status='PASS', episodes=len(rows), frames=offset,
                        reused_episodes=sum(bool(r['reused']) for r in rows),
                        newly_encoded_episodes=sum(not r['reused'] for r in rows),
                        video_reencoded=False, video_copy='INDEPENDENT_BYTE_IDENTICAL_FILES',
                        state_action_timestamp_preserved=True, checked_frames=len(checked),
                        action_horizon=100, normalization_note='Recompute OpenPI train-split normalization; do not reuse old norm_stats.json.',
                        sources=provenance)
    write_json(output / 'merge_report.json', merge_report)
    return report
