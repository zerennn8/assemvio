"""Paid-call budget shared by every Meta API client (SAM 3.1, Muse Spark, ...).

CLAUDE.md rule 1: no budget stated in the session means zero calls. The cap is MAX_API_CALLS in .env, counted
per calendar day in one JSON ledger, so restarts don't reset it and every client draws from the same pool.
"""
import json
import os
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

BUDGET_ENV = "MAX_API_CALLS"
ROOT = Path(__file__).resolve().parent.parent
# Lives under cache/sam/ because SAM was the first paid client; kept there so counts already spent today carry over.
LEDGER = ROOT / "cache" / "sam" / "calls.json"     # gitignored


# One lock per ledger file, shared by every DailyBudget on it (SAM and Spark each make their own), so a
# read-modify-write in one thread can't interleave with another's. Other processes are covered only by
# the atomic replace in _write: a reader sees the old file or the new one, never a truncated one.
_locks = {}
_locks_guard = threading.Lock()


def _lock_for(path):
    with _locks_guard:
        return _locks.setdefault(path.resolve(), threading.Lock())


REPLACE_TRIES, REPLACE_WAIT_S = 5, 0.02


def _replace(src, dst):
    """os.replace, retried on PermissionError: on Windows another process holding the ledger open (a second
    client mid-read, antivirus) makes it fail briefly. After REPLACE_TRIES the error is raised."""
    for attempt in range(1, REPLACE_TRIES + 1):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if attempt == REPLACE_TRIES:
                raise
            time.sleep(REPLACE_WAIT_S)


def _save_ledger(path, text):
    """Atomic save: the text goes to a sibling .tmp file, which then replaces path in one step, so a reader in
    another process sees the old ledger or the new one, never half of one. A failed save leaves no .tmp behind."""
    os.makedirs(path.parent, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as tmp_file:
        tmp_file.write(text)
    tmp, saved = Path(tmp_file.name), False
    try:
        _replace(tmp, path)
        saved = True
    finally:
        if not saved:   # any failure, Ctrl-C included
            tmp.unlink(missing_ok=True)


class BudgetExceeded(Exception):
    pass


class DailyBudget:
    """Paid-call cap per calendar day, kept in a JSON ledger {date: calls} so restarts don't reset it.
    spend() runs before the request: a request the server rejects may still be billed."""

    def __init__(self, max_calls, ledger=LEDGER, today=lambda: date.today().isoformat()):
        self.max_calls, self.ledger, self.today = max_calls, Path(ledger), today
        self._lock = _lock_for(self.ledger)

    def _read(self):
        return json.loads(self.ledger.read_text()) if self.ledger.is_file() else {}

    @property
    def used(self):
        with self._lock:
            return self._read().get(self.today(), 0)

    def spend(self, what="API call"):
        with self._lock:
            data = self._read()
            used = data.get(self.today(), 0)
            if used >= self.max_calls:
                raise BudgetExceeded(f"{what} refused: {used} of {self.max_calls} calls already used today "
                                     f"({BUDGET_ENV} in .env)")
            data[self.today()] = used + 1
            self._write(data)

    def refund(self):
        """Give back one call spent today, for a request the API documents as unbilled (e.g. 429)."""
        with self._lock:
            data = self._read()
            used = data.get(self.today(), 0)
            if used > 0:
                data[self.today()] = used - 1
                self._write(data)

    def _write(self, data):
        _save_ledger(self.ledger, json.dumps(data, indent=1) + "\n")
