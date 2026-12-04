"""Finalize a detached clip off the simulator thread. No USD or device calls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time


class DetachedCameraRecording:
    def __init__(self, writer, root, expected, rig_metadata):
        self.writer, self.root = writer, Path(root)
        self.expected, self.rig_metadata = expected, rig_metadata

    def finish(self):
        result = dict(self.writer.finish(), expected=self.expected)
        (self.root/'cameras/rig.json').write_text(
            json.dumps(self.rig_metadata, indent=2)+'\n')
        return result


class ClipFinalizer:
    """One owned job; polling is nonblocking, exit explicitly joins the worker.

    NEW/REC/library mutation waits for publication, while control and RST can
    continue. Background indexing works on a detached workflow snapshot.
    """
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clip-finalize')
        self.future = None
        self.pending = None

    @property
    def busy(self):
        return self.future is not None

    def start(self, recorder, camera, *, complete=True, outcome=None, index_update=None):
        if self.busy:
            raise ValueError('SAVE pending; wait before starting another clip')
        self.pending = dict(path=str(recorder.root), status='SAVING',
                            outcome=outcome or 'UNLABELLED', started_monotonic_s=time.monotonic())
        self.future = self.pool.submit(self._finish, recorder, camera, complete, outcome, index_update)
        return dict(self.pending)

    @staticmethod
    def _finish(recorder, camera, complete, outcome, index_update):
        started = time.monotonic()
        result = dict(path=str(recorder.root), outcome=outcome or 'UNLABELLED', status='INCOMPLETE')
        try:
            camera_result = camera.finish()
            result['camera_writer'] = camera_result
            good = bool(complete and recorder.count and camera_result['written']
                        and camera_result['written'] == camera_result['expected']
                        and not camera_result['error'] and not camera_result['dropped_steps'])
            recorder.close(good)
            result.update(status=recorder.manifest['status'],
                          trajectory_writer=recorder.manifest['trajectory_writer'])
        except Exception as exc:
            result['finalization_error'] = repr(exc)
            # Drain the JSON writer even if camera close failed. A failure must
            # never leave an apparently usable COMPLETE manifest.
            try:
                recorder.writer.finish()
                recorder.manifest.update(status='INCOMPLETE', finalization_error=repr(exc))
                recorder._manifest()
            except Exception as secondary:
                result['cleanup_error'] = repr(secondary)
        update = None
        if index_update:
            try:
                update = index_update(recorder.root)
            except Exception as exc:
                result['index_error'] = repr(exc)
        result['finalization_wall_s'] = time.monotonic()-started
        return result, update

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        result = self.future.result()
        self.future, self.pending = None, None
        return result

    def close(self):
        # Only process exit may wait; the physics loop always uses poll().
        self.pool.shutdown(wait=True)
        return self.poll()
