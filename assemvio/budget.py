"""Paid-call budget shared by every Meta API client (SAM 3.1, Voice Transcribe, ...).

CLAUDE.md rule 1: no budget stated in the session means zero calls. The cap is MAX_API_CALLS in .env, counted
per calendar day in one JSON ledger, so restarts don't reset it and every client draws from the same pool.
"""
import json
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


class DailyBudget:
    """Paid-call cap per calendar day, kept in a JSON ledger {date: calls} so restarts don't reset it.
    spend() runs before the request: a request the server rejects may still be billed."""

    def __init__(self, max_calls, ledger=LEDGER, today=lambda: date.today().isoformat()):
        self.max_calls, self.ledger, self.today = max_calls, Path(ledger), today

    def _read(self):
        return json.loads(self.ledger.read_text()) if self.ledger.is_file() else {}

    @property
    def used(self):
        return self._read().get(self.today(), 0)

    def spend(self, what="API call"):
        data = self._read()
        used = data.get(self.today(), 0)
        if used >= self.max_calls:
            raise BudgetExceeded(f"{what} refused: {used} of {self.max_calls} calls already used today "
                                 f"({BUDGET_ENV} in .env)")
        data[self.today()] = used + 1
        self._write(data)

    def refund(self):
        """Give back one call spent today, for a request the API documents as unbilled (e.g. 429)."""
        data = self._read()
        used = data.get(self.today(), 0)
        if used > 0:
            data[self.today()] = used - 1
            self._write(data)

    def _write(self, data):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps(data, indent=1) + "\n")
