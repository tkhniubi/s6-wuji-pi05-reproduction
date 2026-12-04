"""One bounded worker preserves per-file row order; overflow invalidates a clip."""
import json
from pathlib import Path
import queue
import threading
import time


class JsonStream:
    def __init__(self, owner, name):self.owner,self.name=owner,name
    def enqueue(self, value):self.owner.submit(self.name,value)
    def flush(self):pass  # Final finish() drains and closes; no main-thread I/O.
    def close(self):pass


class JsonWriter:
    def __init__(self, root, names, capacity=4096):
        self.root=Path(root);self.names=names;self.queue=queue.Queue(maxsize=capacity)
        self.dropped=0;self.written=0;self.peak_queue=0;self.error=None;self.seconds=0.;self.finished=False
        self.thread=threading.Thread(target=self._run,name='trajectory-json-writer',daemon=True)
        self.thread.start()

    def stream(self, name):return JsonStream(self,name)

    def submit(self, name, value):
        if self.finished:raise RuntimeError('JSON writer already finished')
        if self.error:self.dropped+=1;return
        try:self.queue.put_nowait((name,value))
        except queue.Full:self.dropped+=1
        self.peak_queue=max(self.peak_queue,self.queue.qsize())

    def _run(self):
        files={}
        try:
            files={n:(self.root/n).open('x') for n in self.names}
            while True:
                item=self.queue.get()
                try:
                    if item is None:break
                    if self.error:continue
                    started=time.perf_counter()
                    name,value=item
                    try:
                        files[name].write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                        self.written+=1
                    except Exception as exc:self.error=repr(exc)
                    self.seconds+=time.perf_counter()-started
                finally:self.queue.task_done()
        except Exception as exc:self.error=repr(exc)
        finally:
            for file in files.values():file.close()

    def finish(self):
        if not self.finished:
            if self.thread.is_alive():self.queue.put(None,timeout=30.);self.thread.join(timeout=30.)
            if self.thread.is_alive():raise RuntimeError('trajectory writer did not finish')
            self.finished=True
        return dict(written=self.written,dropped=self.dropped,peak_queue=self.peak_queue,
                    error=self.error,worker_encode_write_s=self.seconds,finished=self.finished)
