"""Timing logs in ms: TIMINGS.timed("shape") around a call, TIMINGS.report() -> p50/p95 per item.

Used by scripts/perf_demo.py (docs/PERF.md) and the real demo's log. Thread-safe: the worker thread records
its jobs while the camera loop records frames.
"""
import logging
import threading
import time
from contextlib import contextmanager

import numpy as np

log = logging.getLogger("assemvio.perf")


class Timings:
    def __init__(self, clock=time.perf_counter):
        self.clock, self.ms, self._lock = clock, {}, threading.Lock()

    def add(self, name, ms):
        with self._lock:
            self.ms.setdefault(name, []).append(ms)
        log.debug("%s %.1f ms", name, ms)

    @contextmanager
    def timed(self, name):
        t0 = self.clock()
        try:
            yield
        finally:
            self.add(name, (self.clock() - t0) * 1000)

    def wrap(self, name, fn):
        """fn, timed under name on every call."""
        def timed_fn(*a, **kw):
            with self.timed(name):
                return fn(*a, **kw)
        return timed_fn

    def report(self):
        """{name: (n, p50 ms, p95 ms, max ms)}."""
        with self._lock:
            return {k: (len(v), float(np.percentile(v, 50)), float(np.percentile(v, 95)), float(max(v)))
                    for k, v in sorted(self.ms.items()) if v}

    def table(self):
        rows = ["| item | n | p50 ms | p95 ms | max ms |", "|---|---:|---:|---:|---:|"]
        rows += [f"| {k} | {n} | {p50:.1f} | {p95:.1f} | {mx:.1f} |" for k, (n, p50, p95, mx) in self.report().items()]
        return "\n".join(rows)


TIMINGS = Timings()
