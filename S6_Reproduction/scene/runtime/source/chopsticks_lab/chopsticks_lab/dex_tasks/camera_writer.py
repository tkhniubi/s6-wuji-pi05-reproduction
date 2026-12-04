"""Bounded asynchronous raw-array writer; never blocks the simulation on encode.

Queue overflow remains explicit and invalidates the recording for normal export.
The single writer preserves increasing frame order. It never commands a robot.
"""
import hashlib
import io
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import threading
import time
import zipfile


class CameraArrayWriter:
    def __init__(self, output, capacity=16):
        self.output=Path(output)
        self.queue=queue.Queue(maxsize=capacity)
        self.slots=threading.BoundedSemaphore(capacity)
        self.written=0;self.dropped=[];self.error=None;self.peak_queue=0;self.finished=False
        self.write_seconds=0.;self.max_write_seconds=0.;self.raw_bytes=0;self.max_queue_age=0.
        self.thread=threading.Thread(target=self._run,name='dex-camera-writer',daemon=True)
        self.thread.start()

    def submit(self, frames, meta):
        # capture() already owns copied arrays; no next frame mutates these.
        if self.finished:raise RuntimeError('camera writer already finalized')
        if self.error:
            self.dropped.append(meta['completed_step']);return
        if not self.slots.acquire(blocking=False):
            self.dropped.append(meta['completed_step']);return
        try:self.queue.put_nowait((frames,dict(meta),time.monotonic()))
        except queue.Full:
            self.slots.release();self.dropped.append(meta['completed_step'])
        self.peak_queue=max(self.peak_queue,self.queue.qsize())

    @staticmethod
    def write_one(output, frames, meta, stream):
        import numpy as np
        from PIL import Image
        path=output/f"sample_{meta['sample_id']:06d}.npz"
        # Low compression is lossless, substantially cheaper than zlib level 6.
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for camera,data in frames.items():
                for name,value in data.items():
                    with archive.open(camera+'_'+name+'.npy','w') as member:
                        np.lib.format.write_array(member,np.asanyarray(value),allow_pickle=False)
                if meta['sample_id']==1 or meta['completed_step']%240==0:
                    Image.fromarray(data['rgb']).save(output/f'latest_{camera}.png',compress_level=1)
        stream.write(json.dumps(dict(meta,arrays_file=path.name,
            arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))+'\n')

    def _encode(self, item):
        frames,meta,enqueued=item
        age=time.monotonic()-enqueued
        started=time.perf_counter()
        stream=io.StringIO()
        self.write_one(self.output,frames,meta,stream)
        return (stream.getvalue(),time.perf_counter()-started,age,
                sum(v.nbytes for data in frames.values() for v in data.values()))

    def _run(self):
        try:
            # Compression releases the GIL. Two encoders overlap CPU work with
            # rendering, but commit index rows in submission order, never in
            # completion order. Capacity includes queued AND in-flight images.
            with (self.output/'frames.jsonl').open('w') as stream, ThreadPoolExecutor(max_workers=2) as pool:
                pending=deque();closing=False
                while not closing or pending:
                    if not closing and len(pending)<2:
                        item=self.queue.get()
                        if item is None:
                            closing=True;self.queue.task_done()
                        else:pending.append(pool.submit(self._encode,item))
                    if pending and (closing or len(pending)>=2):
                        try:
                            row,elapsed,age,nbytes=pending.popleft().result()
                            stream.write(row);self.written+=1
                            self.write_seconds+=elapsed
                            self.max_write_seconds=max(self.max_write_seconds,elapsed)
                            self.max_queue_age=max(self.max_queue_age,age);self.raw_bytes+=nbytes
                        except Exception as exc:self.error=repr(exc)
                        finally:self.slots.release();self.queue.task_done()
                stream.flush()
        except Exception as exc:self.error=repr(exc)

    def finish(self):
        if not self.finished:
            if self.thread.is_alive():
                self.queue.put(None,timeout=30.)
                self.thread.join(timeout=30.)
            if self.thread.is_alive():raise RuntimeError('camera writer did not finish in 30 seconds')
            self.finished=True
            (self.output/'writer_summary.json').write_text(json.dumps(self.summary(),indent=2)+'\n')
        return self.summary()

    def summary(self):
        return dict(mode='BOUNDED_ASYNC_LOSSLESS_NPZ_LEVEL1',written=self.written,
            encoder_workers=2,capacity_includes_inflight=True,
            dropped_steps=self.dropped,peak_queue=self.peak_queue,capacity=self.queue.maxsize,
            worker_write_seconds=self.write_seconds,worker_max_write_ms=1000*self.max_write_seconds,
            worker_mean_write_ms=1000*self.write_seconds/self.written if self.written else None,
            raw_bytes_written=self.raw_bytes,max_queue_age_s=self.max_queue_age,
            error=self.error,finished=self.finished)
