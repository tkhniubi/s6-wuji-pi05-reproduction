"""Bounded wall-clock timings for the single-process simulation, not GPU kernels.

Named children (camera readback, encode, etc.) are nested: do not add them to
their parent when computing utilization. No hardware or simulator imports.
"""
from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
import resource
import time


class RuntimePerformance:
    def __init__(self):
        self.started = time.monotonic()
        self.rows = {}
        self.memory = []
        self.last_memory = 0.
        self.initial_faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt

    def add(self, name, seconds):
        row = self.rows.setdefault(name, dict(count=0, total_s=0., max_s=0., recent=deque(maxlen=4096)))
        row['count'] += 1
        row['total_s'] += seconds
        row['max_s'] = max(row['max_s'], seconds)
        row['recent'].append(seconds)

    @contextmanager
    def section(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter()-start)

    def call(self, name, fn, *args, **kwargs):
        with self.section(name):
            return fn(*args, **kwargs)

    def sample_memory(self, simulated_seconds):
        now = time.monotonic()
        if now-self.last_memory < 1.:
            return
        self.last_memory = now
        status = Path('/proc/self/status').read_text().splitlines()
        values = {s.split(':')[0]: int(s.split()[1]) for s in status
                  if s.startswith(('VmRSS:', 'VmSwap:', 'VmHWM:'))}
        values.update(wall_s=now-self.started, simulated_seconds=simulated_seconds,
                      major_faults=resource.getrusage(resource.RUSAGE_SELF).ru_majflt-self.initial_faults)
        self.memory.append(values)
        # Long operator sessions keep a bounded diagnostic history.
        if len(self.memory) > 3600:
            self.memory = self.memory[::2]

    def summary(self, simulated_seconds):
        wall = time.monotonic()-self.started
        rows = {}
        for name, row in self.rows.items():
            recent = sorted(row['recent'])
            rows[name] = dict(count=row['count'], total_s=row['total_s'],
                mean_ms=1000*row['total_s']/row['count'], max_ms=1000*row['max_s'],
                recent_p95_ms=1000*recent[int(.95*(len(recent)-1))])
        return dict(scope='WALL_TIME_INCLUDING_SYNCHRONIZATION; NESTED_PHASES_NOT_ADDITIVE',
                    simulated_seconds=simulated_seconds, wall_seconds=wall,
                    real_time_factor=simulated_seconds/wall if wall else None,
                    wall_minus_simulation_seconds=wall-simulated_seconds,
                    phases=rows, memory_kib=self.memory)

    def write(self, path, simulated_seconds):
        path = Path(path)
        temp = path.with_name(path.name+'.tmp')
        temp.write_text(json.dumps(self.summary(simulated_seconds), indent=2)+'\n')
        temp.replace(path)
