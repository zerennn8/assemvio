"""Paid-call budget. CLAUDE.md rule 1: no budget stated in the session means zero calls."""

# The builder sets this (or passes ApiBudget(n)) when they state a budget for the session. Zero until then.
MAX_API_CALLS = 0


class BudgetExceeded(Exception):
    pass


class ApiBudget:
    """Counts paid requests in this process. spend() runs before the request, because a request the server
    rejects (429, 5xx) may still be billed. Cache hits never call it."""

    def __init__(self, max_calls=None):
        self.max_calls = MAX_API_CALLS if max_calls is None else max_calls
        self.used = 0

    def spend(self, what="API call"):
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"{what} refused: {self.used} of {self.max_calls} budgeted calls already used "
                                 f"(set knowforge.voice.budget.MAX_API_CALLS once you've stated a budget)")
        self.used += 1
