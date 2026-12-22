"""One worker thread + one queue for the slow calls (the shape check, the model, TTS, learn), so the camera loop never waits.

    w = Worker()
    job = w.submit("shape", fn, step_id=2, frame_id="ab12...", on_done=apply)   # returns at once
    w.poll(current_step=2)   # main thread, once per frame: on_done(job) for each finished job that counts

Each job carries job_id (increasing), kind, step_id, frame_id and t_monotonic (when it was submitted), the
same tags a crosscheck.Look carries. fn runs on the worker; on_done runs on whichever thread calls poll()
(the camera loop), so only that thread touches the mentor's state. A job's exception is handed to on_done
as job.error, never raised on the worker.

What poll() applies (P4-3): never a cancelled job (cancel() before it starts means it never runs; while it
runs, it finishes and its result is thrown away: a shape check or a model call can't be interrupted), only the newest
job of each kind (an older one that finishes later is stale), and only if its step_id is the current step
(None on either side matches anything). Every finished job is marked polled, applied or not.

Why one thread, not a pool: the shape check, the model and TTS are each one at a time anyway (one camera, one speaker, one
budget ledger), and a single thread keeps pyttsx3 on one thread (its SAPI5 driver is tied to it on Windows).
submit() never blocks (an unbounded queue), so it is safe from any thread.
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
    data: object = None   # the caller's own tags (speech: its text and whether it is an instruction)
    cancelled: bool = False
    started: bool = False
    polled: bool = False   # poll() has seen it finished, whether it was applied or dropped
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
        self._latest = {}   # kind -> job_id of the newest job of that kind
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ any thread

    def submit(self, kind, fn, step_id=None, frame_id=None, on_done=None, replace_queued=False, data=None):
        """replace_queued: cancel this kind's jobs that are queued but not started (speech, P4-4: the newest
        words replace words not yet said; words being said finish)."""
        job = Job(next(self._ids), kind, fn, step_id, frame_id, self.clock(), on_done, data)
        with self._lock:
            if replace_queued:
                for j in self._live:
                    if j.kind == kind and not j.started:
                        j.cancelled = True
            self._live.append(job)
            self._latest[kind] = job.job_id
        self._queue.put(job)
        return job

    def take_queued(self, kind):
        """Cancel this kind's jobs that are queued but not started and return them, oldest first, so the
        caller can fold them into its next job (speech, P4b-3). A job already started is never taken."""
        with self._lock:
            taken = [j for j in self._live if j.kind == kind and not j.started and not j.cancelled]
            for j in taken:
                j.cancelled = True
        return taken

    def running(self, kind):
        """The job of this kind being run right now (started, not finished), or None."""
        with self._lock:
            return next((j for j in self._live if j.kind == kind and j.started), None)

    def cancel(self, job_id):
        """Mark a queued or running job cancelled. True if it was live and not cancelled already."""
        with self._lock:
            for j in self._live:
                if j.job_id == job_id and not j.cancelled:
                    j.cancelled = True
                    return True
        return False

    def cancel_kinds(self, kinds):
        """Cancel every live job of these kinds; returns their job_ids, oldest first."""
        with self._lock:
            hit = [j for j in self._live if j.kind in kinds and not j.cancelled]
            for j in hit:
                j.cancelled = True
        return [j.job_id for j in hit]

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
            job.polled = True
            why = ("cancelled" if job.cancelled else
                   "a newer job of this kind" if job.job_id < self._latest.get(job.kind, 0) else
                   "another step" if None not in (job.step_id, current_step) and job.step_id != current_step else
                   None)
            if why is not None:
                log.info("job %d (%s) dropped: %s; step %s, frame %s, t %s (now step %s)", job.job_id, job.kind,
                         why, job.step_id, job.frame_id, job.t_monotonic, current_step)
                continue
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
            with self._lock:   # atomic with submit's replace_queued: a job is either cancelled or started
                job.started = not job.cancelled
            if not job.started:   # cancelled before it started: never run
                self._finish(job)
                continue
            # how long it queued: for speech, the start latency the worker hears (P4b-4)
            self.timings.add(f"{job.kind}_wait", (self.clock() - job.t_monotonic) * 1000)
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
        if job.on_done is None:
            job.polled = True   # nothing to apply (speech): don't keep it for a poll that may never come
        else:
            self._done.put(job)
        job.finished.set()
