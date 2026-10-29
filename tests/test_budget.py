"""The shared paid-call ledger: knowforge/budget.py."""
import tempfile
import unittest
from pathlib import Path

from knowforge.budget import BudgetExceeded, DailyBudget


class DailyBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = Path(tmp.name) / "calls.json"

    def budget(self, max_calls=3, day="2026-10-28"):
        return DailyBudget(max_calls, self.ledger, today=lambda: day)

    def test_refund_gives_one_call_back(self):
        b = self.budget(max_calls=1)
        b.spend()
        with self.assertRaises(BudgetExceeded):
            b.spend()
        b.refund()
        self.assertEqual(b.used, 0)
        b.spend()

    def test_refund_never_goes_below_zero(self):
        b = self.budget()
        b.refund()
        self.assertEqual(b.used, 0)

    def test_refund_only_touches_today(self):
        self.budget(day="2026-10-27").spend()
        self.budget(day="2026-10-28").refund()
        self.assertEqual(self.budget(day="2026-10-27").used, 1)


if __name__ == "__main__":
    unittest.main()
