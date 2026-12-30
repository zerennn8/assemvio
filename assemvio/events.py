"""Event log: one JSON object per line, for shift_report and blind_eval to read after the shift.

    {"t_wall": "2026-11-02T10:00:05.312", "t_monotonic": 812.4, "session_id": "3f2a...", "step_id": 2,
     "kind": "verdict", "payload": {"state": "FAIL", "errors": [...]}}

kind is one of KINDS. Every payload goes through redact() first. Writing never raises into the caller: the
mentor must keep talking if the disk is full, so a failed write logs a warning and is dropped.
Rows hold steps, parts and verdicts, never who built.
"""
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from .budget import REPLACE_TRIES, REPLACE_WAIT_S, _lock_for

log = logging.getLogger("assemvio.events")

KINDS = ("check", "verdict", "speak", "learn", "key", "cancel", "vote", "override", "heard")
FIELDS = ("t_wall", "t_monotonic", "session_id", "step_id", "kind", "payload")
REDACTED = "[redacted]"
# A key name that may carry a secret; its value is replaced whatever it is.
SECRET_KEY = re.compile(r"key|token|secret|password|passwd|auth|credential|cookie", re.IGNORECASE)
# Secret-shaped text inside any string: "Bearer x", sk-/pk- style keys, and long unbroken key-like runs.
SECRET_TEXT = re.compile(r"Bearer\s+\S+|\b[sp]k-[A-Za-z0-9_\-]{8,}|\b[A-Za-z0-9_\-]{32,}\b")


def redact(value):
    """A copy of value with secrets replaced by REDACTED: values under secret-looking keys, and secret-shaped
    text in strings. Anything json can't hold becomes its str() so one odd payload can't break the line."""
    if isinstance(value, dict):
        return {str(k): REDACTED if SECRET_KEY.search(str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return SECRET_TEXT.sub(REDACTED, value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(str(value))


class EventLog:
    """Appends events to a JSONL file. The lock is budget's per-file lock, so threads (the shape check worker, the
    speech lane, the UI loop) never interleave half-lines; each event is one write() of one full line."""

    def __init__(self, path, session_id=None, wall=lambda: datetime.now().isoformat(timespec="milliseconds"),
                 monotonic=time.monotonic):
        self.path = Path(path)
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.wall, self.monotonic = wall, monotonic
        self._lock = _lock_for(self.path)

    def write(self, kind, step_id, **payload):
        """Append one event; returns it as written, or None if it was dropped (warning logged)."""
        try:
            if kind not in KINDS:
                raise ValueError(f"kind {kind!r} is not one of {', '.join(KINDS)}")
            event = {"t_wall": self.wall(), "t_monotonic": self.monotonic(), "session_id": self.session_id,
                     "step_id": step_id, "kind": kind, "payload": redact(payload)}
            line = json.dumps(event) + "\n"
            with self._lock:
                self._append(line)
            return event
        except Exception as e:   # never into the caller: a lost log line must not stop the mentor
            log.warning("event dropped (%s, step %s): %s: %s", kind, step_id, type(e).__name__, e)
            return None

    def _append(self, line):
        """Same retry as budget._replace: on Windows another reader holding the file fails the open briefly."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, REPLACE_TRIES + 1):
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line)
                return
            except PermissionError:
                if attempt == REPLACE_TRIES:
                    raise
                time.sleep(REPLACE_WAIT_S)


_current = None
_current_guard = threading.Lock()


def configure(path, session_id=None):
    """Set the log log_event writes to (None turns it off). Returns the EventLog, or None."""
    global _current
    with _current_guard:
        _current = EventLog(path, session_id) if path is not None else None
        return _current


def start_session(logs_dir, session_id=None):
    """configure() on logs_dir/<session_id>.jsonl, one file per run (a fresh 12-hex id if none is given)."""
    session_id = session_id or uuid.uuid4().hex[:12]
    return configure(Path(logs_dir) / f"{session_id}.jsonl", session_id)


def log_event(kind, step_id, **payload):
    """One-line call site for the mentor: log_event("verdict", step.id, state=v.state). A no-op until
    configure() is called, so tests and tools that never configure write nothing."""
    target = _current
    return target.write(kind, step_id, **payload) if target is not None else None


def read_events(path):
    """Every well-formed event in a JSONL file, in file order. A line that isn't a JSON object with all of
    FIELDS is skipped with a warning naming file:line; a missing file is no events."""
    path = Path(path)
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                if not isinstance(e, dict) or not all(k in e for k in FIELDS):
                    raise ValueError("not an event object")
            except ValueError as err:   # JSONDecodeError is a ValueError
                log.warning("skipped corrupt event %s:%d: %s", path.name, n, err)
                continue
            out.append(e)
    return out
