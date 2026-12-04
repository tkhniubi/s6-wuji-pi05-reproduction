"""Copy the verified ACT cache into this Slurm job's private tmpfs directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path('/public_hw/home/eng_ywang/TKH/s6')
ACT = Path('/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/act')
job = os.environ['SLURM_JOB_ID']
p = argparse.ArgumentParser()
p.add_argument('--destination', required=True, type=Path)
args = p.parse_args()
destination = args.destination.resolve()
assert destination.parent.parent == Path('/dev/shm')
assert destination.parent.name.startswith(f'tkh-act-{os.getuid()}-{job}.')
source = ACT / 'cache/data224_v1'
raw_manifest = (source / 'manifest.json').read_bytes()
manifest = json.loads(raw_manifest)
assert manifest['status'] == 'PASS' and len(manifest['episodes']) == 300
files = [(source / f'episode_{row["episode_index"]:06d}' / name, expected)
         for row in manifest['episodes'] for name, expected in row['cache_sha256'].items()]
total_bytes = sum(path.stat().st_size for path, _ in files)
free_bytes = shutil.disk_usage('/dev/shm').free
assert free_bytes > total_bytes + 2 * 2**30, (free_bytes, total_bytes)
assert int(os.environ['SLURM_MEM_PER_NODE'])*2**20 >= total_bytes + 64*2**30, 'Cache plus 64GiB headroom exceeds job memory'
destination.mkdir(exist_ok=False)
start = time.monotonic()
print(json.dumps({'event': 'local_cache_staging', 'job_id': job, 'files': len(files),
                  'bytes': total_bytes, 'free_tmpfs_bytes': free_bytes,
                  'destination': str(destination)}), flush=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_verified(item):
    path, expected = item
    relative = path.relative_to(source)
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial')
    digest = hashlib.sha256()
    with path.open('rb') as stream, temporary.open('xb') as out:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
            out.write(chunk)
    assert digest.hexdigest() == expected, f'Source cache SHA mismatch: {relative}'
    assert sha(temporary) == expected, f'Copied cache SHA mismatch: {relative}'
    temporary.replace(target)
    return str(relative)


completed = []
with ThreadPoolExecutor(max_workers=4) as pool:
    for future in as_completed([pool.submit(copy_verified, item) for item in files]):
        completed.append(future.result())
        if len(completed) % 25 == 0 or len(completed) == len(files):
            print(json.dumps({'event': 'local_cache_copy_progress', 'files': len(completed),
                              'total': len(files), 'seconds': round(time.monotonic() - start, 1)}), flush=True)
for row in manifest['episodes']:
    relative = Path(f'episode_{row["episode_index"]:06d}') / 'manifest.json'
    assert json.loads((source / relative).read_text()) == row
    shutil.copy2(source / relative, destination / relative)
(destination / 'manifest.json').write_bytes(raw_manifest)
report = {'status': 'PASS', 'job_id': job, 'source': str(source), 'destination': str(destination),
          'bytes': total_bytes, 'verified_files': len(completed), 'episodes': 300,
          'all_npy_sha256_checked_before_and_after_copy': True,
          'manifest_sha256': hashlib.sha256(raw_manifest).hexdigest(),
          'elapsed_seconds': time.monotonic() - start,
          'stage_script_sha256': sha(Path(__file__).resolve())}
(destination.parent / 'staging_report.json').write_text(json.dumps(report, indent=2) + '\n')
(ACT.parent / f'records/local_cache_{job}.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS: ' + json.dumps(report), flush=True)
