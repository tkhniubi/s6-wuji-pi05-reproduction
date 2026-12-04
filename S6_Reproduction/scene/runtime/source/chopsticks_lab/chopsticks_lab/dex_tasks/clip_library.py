"""Stable short clip names and reversible deletion; raw clip contents stay intact."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import uuid

from ..dual_teleop.session import atomic_json

TRASH = '.trajectory_trash'
OUTCOME_LABELS = {None: 'UNL', 'success': 'OK', 'failure': 'FAIL', 'discard': 'DROP'}


def is_trashed(path):
    return TRASH in Path(path).parts


class ClipLibrary:
    """One task-wide index. Numbers never change on refresh, restart or deletion."""
    def __init__(self, path, task_id, roots):
        self.path, self.task_id = Path(path), task_id
        self.roots = [Path(p).resolve() for p in roots]

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                data = json.loads(self.path.read_text())
                if data.get('schema') != 'dex_clip_library.v1' or data.get('task_id') != self.task_id:
                    raise ValueError('clip library task/schema mismatch')
            else:
                data = dict(schema='dex_clip_library.v1', task_id=self.task_id,
                            next_number=1, clips={}, deletions=[])
            yield data
            atomic_json(self.path, data)

    @staticmethod
    def _number(data):
        number = data['next_number']
        data['next_number'] += 1
        return f'A{number:02d}', number

    def _contained(self, path):
        p = Path(path).absolute()
        if p != p.resolve() or is_trashed(p) or not any(p.is_relative_to(r) for r in self.roots):
            raise ValueError('clip is outside this task library or is a symbolic link')
        return p

    def reserve(self, recordings):
        recordings = self._contained(recordings)
        recordings.mkdir(parents=True, exist_ok=True)
        with self._locked() as data:
            while True:
                short, number = self._number(data)
                root = recordings/short
                if not root.exists():
                    break
            root.mkdir(exist_ok=False)
            data['clips'][str(root)] = dict(id=short, number=number, deleted=False)
        return root

    def annotate(self, entries):
        # Assign old timestamped clips oldest-first once; never rename their files.
        with self._locked() as data:
            for entry in sorted(entries, key=lambda e: (e.get('created_utc', ''), e['path'])):
                key = entry['path']
                if key not in data['clips']:
                    short, number = self._number(data)
                    data['clips'][key] = dict(id=short, number=number, deleted=False)
            result = []
            for entry in entries:
                row = data['clips'][entry['path']]
                if row['deleted']:
                    continue
                badge = OUTCOME_LABELS.get(entry.get('outcome'), 'UNL')
                suffix = '' if entry['status'] == 'COMPLETE' else ' | INC'
                if not entry['has_snapshot']:
                    suffix += ' | LEG'
                result.append(dict(entry, clip_id=row['id'], number=row['number'],
                                   label=f"{row['id']} | {badge}{suffix}"))
        return sorted(result, key=lambda e: e['number'], reverse=True)

    def delete(self, path):
        root = self._contained(path)
        manifest = json.loads((root/'trajectory_manifest.json').read_text())
        if manifest.get('task_id') != self.task_id or manifest.get('status') == 'OPEN':
            raise ValueError('cannot delete another task or an open recording')
        with self._locked() as data:
            row = data['clips'].get(str(root))
            if not row or row['deleted']:
                raise ValueError('clip is not in the active library')
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            target = root.parent/TRASH/(row['id']+'_'+stamp+'_'+uuid.uuid4().hex[:6])
            target.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(clip_id=row['id'], original=str(root), trash=str(target),
                           deleted_at=datetime.now(timezone.utc).isoformat(), restored=False)
            # Receipt is outside the clip; hashes and raw annotations are untouched.
            receipt_path = target.with_suffix('.json')
            atomic_json(receipt_path, receipt)
            root.rename(target)
            try:
                row['deleted'] = True
                data['deletions'].append(receipt)
                atomic_json(self.path, data)
            except Exception:
                target.rename(root)
                receipt_path.unlink(missing_ok=True)
                raise
        return receipt

    def undo(self):
        with self._locked() as data:
            receipt = next((r for r in reversed(data['deletions']) if not r['restored']), None)
            if receipt is None:
                raise ValueError('no deleted clip to restore')
            root = self._contained(receipt['original'])
            target = Path(receipt['trash'])
            if root.exists() or not target.is_dir() or target.parent != root.parent/TRASH:
                raise ValueError('restore path is occupied or trash is unavailable')
            target.rename(root)
            try:
                receipt['restored'] = True
                data['clips'][str(root)]['deleted'] = False
                atomic_json(self.path, data)
            except Exception:
                root.rename(target)
                raise
            atomic_json(target.with_suffix('.json'), receipt)
        return receipt

    def can_undo(self):
        if not self.path.exists():
            return False
        return any(not r['restored'] for r in json.loads(self.path.read_text())['deletions'])


class ReplayPacer:
    """Wall-clock playback pace, preserving every 1/240 s physics action."""
    SPEEDS = (1., .5, 2., 3.)

    def __init__(self):
        self.reset()

    def reset(self):
        self.wall_start = None
        self.steps = 0
        self.speed = 1.

    def after_step(self, now, speed):
        if speed not in self.SPEEDS:
            raise ValueError('unsupported replay speed')
        if self.wall_start is None or self.speed != speed:
            self.wall_start, self.steps, self.speed = now, 0, speed
        self.steps += 1
        # Include rendering in the accumulated deadline, rather than adding
        # a full sleep to each physics step after a slow render.
        return max(0., self.wall_start + self.steps/(240*speed) - now)

    @staticmethod
    def render_interval(speed):
        # At most 30 presentation frames per requested wall second; no action
        # skipping, physics-dt changes or recording of artificial demonstrations.
        return max(8, round(8*speed))
