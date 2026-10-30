"""The shared paid-call ledger: assemvio/budget.py."""
import tempfile
import threading
import unittest
from pathlib import Path

from assemvio.budget import BudgetExceeded, DailyBudget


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

    def test_used_never_sees_a_half_written_ledger(self):
        # A reader in one thread used to catch write_text() mid-truncate and raise JSONDecodeError at char 0.
        writer, reader = self.budget(max_calls=10**6), self.budget(max_calls=10**6)
        errors, stop = [], threading.Event()

        def spend():
            for _ in range(300):
                writer.spend()
            stop.set()

        def read():
            while not stop.is_set():
                try:
                    reader.used
                except ValueError as e:
                    errors.append(e)
                    return

        threads = [threading.Thread(target=spend), threading.Thread(target=read)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(reader.used, 300)


if __name__ == "__main__":
    unittest.main()
