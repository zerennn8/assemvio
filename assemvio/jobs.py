"""One worker thread + one queue for the slow calls (SAM, Spark, TTS, learn), so the camera loop never waits.

    w = Worker()
    job = w.submit("sam", fn, step_id=2, frame_id="ab12...", on_done=apply)   # returns at once
    w.poll(current_step=2)   # main thread, once per frame: on_done(job) for each finished job that counts

Each job carries job_id (increasing), kind, step_id, frame_id and t_monotonic (when it was submitted), the
same tags a crosscheck.Look carries. fn runs on the worker; on_done runs on whichever thread calls poll()
(the camera loop), so only that thread touches the mentor's state. A job's exception is handed to on_done
as job.error, never raised on the worker.

Why one thread, not a pool: SAM, Spark and TTS are each one at a time anyway (one camera, one speaker, one
budget ledger), and a single thread keeps pyttsx3 on one thread (its SAPI5 driver is tied to it on Windows).
submit() never blocks (an unbounded queue), so it is safe from the voice Listener's callback thread too.
"""
import itertools
import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

from .perf import TIMINGS

log = logging.getLogger("assemvio.jobs")

_STOP = object()


@dataclass
class Job:
    job_id: int
    kind: str
    fn: object
    step_id: object = None
    frame_id: str = None
    t_monotonic: float = None
    on_done: object = None
    cancelled: bool = False
    started: bool = False
    result: object = None
    error: BaseException = None
    finished: threading.Event = field(default_factory=threading.Event)


def _com_init():
    """pyttsx3's SAPI5 driver needs COM on the thread that speaks; the main thread gets it from comtypes'
    import, a new thread does not. Best effort: untested on Windows from this container."""
    if sys.platform != "win32":
        return
    try:
        import comtypes
        comtypes.CoInitialize()
    except Exception as e:   # no comtypes (Piper only) or already initialised
        log.info("COM init on the worker skipped: %s", e)


class Worker:
    def __init__(self, clock=time.monotonic, timings=TIMINGS, name="assemvio-worker"):
        self.clock, self.timings = clock, timings
        self._ids = itertools.count(1)
        self._queue = queue.Queue()
        self._done = queue.Queue()
        self._lock = threading.Lock()
        self._live = []   # submitted and not yet finished, oldest first
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ any thread

    def submit(self, kind, fn, step_id=None, frame_id=None, on_done=None):
        job = Job(next(self._ids), kind, fn, step_id, frame_id, self.clock(), on_done)
        with self._lock:
            self._live.append(job)
        self._queue.put(job)
        return job

    def busy(self, kinds=None):
        """True while any job (of these kinds) is queued or running and not cancelled."""
        with self._lock:
            return any(not j.cancelled and (kinds is None or j.kind in kinds) for j in self._live)

    def drain(self, timeout=None):
        """Wait until every submitted job has finished (tests, shutdown). True if they did in time."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                live = list(self._live)
            if not live:
                return True
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                return False
            live[0].finished.wait(left)

    def stop(self, timeout=1.0):
        self._queue.put(_STOP)
        self._thread.join(timeout)

    # ------------------------------------------------------------ main thread

    def poll(self, current_step=None):
        """Hand each finished job to its on_done. Returns the jobs applied."""
        applied = []
        while True:
            try:
                job = self._done.get_nowait()
            except queue.Empty:
                return applied
            if job.on_done is not None:
                job.on_done(job)
            applied.append(job)

    # ------------------------------------------------------------ worker thread

    def _run(self):
        _com_init()
        while True:
            job = self._queue.get()
            if job is _STOP:
                return
            job.started = True
            try:
                with self.timings.timed(job.kind):
                    job.result = job.fn()
            except BaseException as e:   # handed to on_done; the worker carries on
                job.error = e
                log.info("job %d (%s) failed: %s: %s", job.job_id, job.kind, type(e).__name__, e)
            self._finish(job)

    def _finish(self, job):
        with self._lock:
            if job in self._live:
                self._live.remove(job)
        self._done.put(job)
        job.finished.set()
