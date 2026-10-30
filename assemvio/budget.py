"""Paid-call budget shared by every Meta API client (SAM 3.1, Voice Transcribe, ...).

CLAUDE.md rule 1: no budget stated in the session means zero calls. The cap is MAX_API_CALLS in .env, counted
per calendar day in one JSON ledger, so restarts don't reset it and every client draws from the same pool.
"""
import json
import os
import tempfile
from datetime import date
from pathlib import Path

from . import config_env

BUDGET_ENV = "MAX_API_CALLS"
ROOT = Path(__file__).resolve().parent.parent
# Lives under cache/sam/ because SAM was the first paid client; kept there so counts already spent today carry over.
LEDGER = ROOT / "cache" / "sam" / "calls.json"     # gitignored


# Global kill switch for every provider that makes a network request (SAM, Spark, Glimmer, voice).
# 0 means no request at all, raised as ApiDisabled before any HTTP.
GLOBAL_ENV = "ASSEMVIO_API_MAX_CALLS"
DEFAULT_GLOBAL_CAP = 50
# Per-provider daily caps. Unset: only the global cap (and the provider's older limit, if any) applies.
PROVIDER_ENV = {"sam": "ASSEMVIO_SAM_MAX", "spark": "ASSEMVIO_SPARK_MAX", "voice": "ASSEMVIO_VOICE_MAX"}


class BudgetExceeded(Exception):
    pass


class ApiDisabled(BudgetExceeded):
    """ASSEMVIO_API_MAX_CALLS=0. A BudgetExceeded, so callers that handle a spent budget handle this too."""


def _int_env(name, default, environ):
    """A non-negative int from an ASSEMVIO_* variable; unset or blank gives default."""
    raw = config_env.get(name, None, environ)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(int(raw), 0)
    except ValueError:
        return 0     # a typo in a spend cap means no spending, never unlimited


def global_cap(environ=None):
    return _int_env(GLOBAL_ENV, DEFAULT_GLOBAL_CAP, environ)


def effective_cap(provider, older=None, environ=None):
    """min(provider cap, global cap), and the provider's older limit (MAX_API_CALLS, Spark's 50) when given."""
    if provider not in PROVIDER_ENV:
        raise ValueError(f"unknown provider {provider!r}: one of {sorted(PROVIDER_ENV)}")
    caps = [global_cap(environ), _int_env(PROVIDER_ENV[provider], None, environ), older]
    return min(c for c in caps if c is not None)


def check_enabled(what="API call", environ=None):
    """Raise ApiDisabled when the global kill switch is 0. Every provider calls this before any HTTP."""
    if global_cap(environ) == 0:
        raise ApiDisabled(f"{what} refused: {GLOBAL_ENV}=0 disables every API request")


class _OsLock:
    """Exclusive lock on a lock file, for a checkout without filelock installed (requirements.txt pins it).
    One open file per acquire, so threads of one process exclude each other as well as other processes."""

    def __init__(self, path):
        self.path = str(path)

    def __enter__(self):
        self._f = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(self._f.fileno(), msvcrt.LK_LOCK, 1)   # retries ~10 s, then raises
                    break
                except OSError:
                    continue
        else:
            import fcntl
            fcntl.flock(self._f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            self._f.seek(0)
            msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
        self._f.close()    # closing releases flock


def _lock(path):
    try:
        from filelock import FileLock
    except ImportError:
        return _OsLock(path)
    return FileLock(str(path))


class DailyBudget:
    """Paid-call cap per calendar day, kept in a JSON ledger {date: calls} so restarts don't reset it.

    reserve() runs before the request and counts it under a file lock, so processes and threads sharing
    the ledger can't overspend. There is no refund: a request that failed may still have been billed.
    Every write is a temp file + os.replace, so a reader never sees a half-written (empty) ledger."""

    def __init__(self, max_calls, ledger=LEDGER, today=lambda: date.today().isoformat()):
        self.max_calls, self.ledger, self.today = max_calls, Path(ledger), today
        self._lock_path = self.ledger.with_name(self.ledger.name + ".lock")

    def _locked(self):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        return _lock(self._lock_path)

    def _read(self):
        return json.loads(self.ledger.read_text()) if self.ledger.is_file() else {}

    @property
    def used(self):
        with self._locked():
            return self._read().get(self.today(), 0)

    def reserve(self, what="API call"):
        with self._locked():
            data = self._read()
            used = data.get(self.today(), 0)
            if used >= self.max_calls:
                raise BudgetExceeded(f"{what} refused: {used} of {self.max_calls} calls already used today")
            data[self.today()] = used + 1
            self._write(data)

    spend = reserve     # the older name; same thing

    def _write(self, data):
        fd, tmp = tempfile.mkstemp(dir=self.ledger.parent, prefix=self.ledger.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(data, indent=1) + "\n")
            os.replace(tmp, self.ledger)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
