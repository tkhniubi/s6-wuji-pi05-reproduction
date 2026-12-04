"""Bounded, asynchronous observer MP4/PNG writing; not a training RGB stream."""
import json
from pathlib import Path
import queue
import threading
import time


class ReviewVideoWriter:
    def __init__(self, path, fps=15, capacity=8):
        self.path=Path(path);self.fps=fps
        self.queue=queue.Queue(maxsize=capacity)
        self.written=0;self.dropped=0;self.error=None;self.seconds=0.;self.maximum=0.;self.closed=False
        self.thread=threading.Thread(target=self._run,name='observer-video-writer',daemon=True)
        self.thread.start()

    def append_data(self, rgb, snapshot=None):
        if self.closed:raise RuntimeError('review writer already closed')
        try:self.queue.put_nowait((rgb.copy(),snapshot))
        except queue.Full:self.dropped+=1

    def _run(self):
        try:
            import imageio.v2 as imageio
            with imageio.get_writer(self.path,fps=self.fps,codec='libx264',macro_block_size=2) as writer:
                while True:
                    item=self.queue.get()
                    try:
                        if item is None:break
                        started=time.perf_counter()
                        rgb,snapshot=item
                        writer.append_data(rgb)
                        if snapshot is not None:imageio.imwrite(snapshot,rgb)
                        elapsed=time.perf_counter()-started
                        self.seconds+=elapsed;self.maximum=max(self.maximum,elapsed);self.written+=1
                    finally:self.queue.task_done()
        except Exception as exc:self.error=repr(exc)

    def close(self):
        if self.closed:return
        if self.thread.is_alive():self.queue.put(None,timeout=30.);self.thread.join(timeout=30.)
        if self.thread.is_alive():raise RuntimeError('review writer did not finish')
        self.closed=True
        self.path.with_suffix('.writer.json').write_text(json.dumps(self.summary(),indent=2)+'\n')

    def summary(self):
        return dict(scope='OBSERVER_REVIEW_ONLY_NOT_TRAINING_FRAMES',written=self.written,
            dropped=self.dropped,error=self.error,worker_encode_write_s=self.seconds,
            worker_max_encode_write_ms=1000*self.maximum,capacity=self.queue.maxsize)
