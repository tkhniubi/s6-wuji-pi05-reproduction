"""Small standard-library helpers, safe for metadata-only login-node orchestration."""
import hashlib
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path('/public_hw/home/eng_ywang/TKH/s6')
EXP = ROOT / 'experiments/s6_300_20261101'
SETTINGS = EXP / 'config/settings.json'
TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def event(kind, **fields):
    record = dict(time=now(), event=kind, **fields)
    target = EXP / 'records/events.jsonl'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def require_slurm():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Submit computation with sbatch; do not compute on the login node.')


def snapshot(data):
    """Only stat expected files and read small JSON; never decode/hash dataset here."""
    required = ['meta/info.json', 'meta/episodes.jsonl', 'meta/episodes_stats.jsonl', 'meta/tasks.jsonl',
                'selection.json', 'merge_report.json']
    if not data.is_dir():
        return {'ready_candidate': False, 'reason': 'directory_missing'}
    if any(not (data / p).is_file() for p in required):
        return {'ready_candidate': False, 'reason': 'metadata_incomplete'}
    try:
        info = read(data / 'meta/info.json')
        eps = [json.loads(s) for s in (data / 'meta/episodes.jsonl').read_text().splitlines() if s]
        count = read(SETTINGS)['expected_episodes']
        if info['total_episodes'] != count or len(eps) != count:
            return {'ready_candidate': False, 'reason': 'episode_count_incomplete',
                    'episodes': len(eps)}
        cameras = [k for k, v in info['features'].items() if v['dtype'] == 'video']
        if len(cameras) != 3:
            return {'ready_candidate': False, 'reason': 'expected_three_cameras'}
        for ep in eps:
            values = dict(episode_index=ep['episode_index'],
                          episode_chunk=ep['episode_index'] // info['chunks_size'])
            required.append(info['data_path'].format(**values))
            required.extend(info['video_path'].format(video_key=k, **values) for k in cameras)
        rows = []
        for name in sorted(required):
            path = data / name
            if not path.resolve().is_relative_to(data.resolve()):
                raise ValueError('Path escapes dataset root')
            st = path.stat()
            if st.st_size <= 0:
                raise ValueError('Empty file: ' + name)
            rows.append((name, st.st_size, st.st_mtime_ns))
        return {'ready_candidate': True, 'files': len(rows),
                'bytes': sum(x[1] for x in rows),
                'fingerprint': hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
    except (ValueError, OSError, KeyError, TypeError) as error:
        return {'ready_candidate': False, 'reason': str(error)}
