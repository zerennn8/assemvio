"""The shared paid-call ledger: assemvio/budget.py."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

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


class ReplaceRetryTests(unittest.TestCase):
    """Windows refuses os.replace with PermissionError while another process has the ledger open."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = Path(tmp.name) / "calls.json"
        self.budget = DailyBudget(5, self.ledger, today=lambda: "2026-10-29")

    def test_write_retries_twice_then_succeeds(self):
        import os
        real, calls = os.replace, []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) <= 2:
                raise PermissionError("in use")
            return real(src, dst)

        with mock.patch("assemvio.budget.os.replace", flaky), mock.patch("assemvio.budget.time.sleep") as sleep:
            self.budget.spend()
        self.assertEqual(len(calls), 3)
        self.assertEqual([c.args for c in sleep.call_args_list], [(0.02,), (0.02,)])
        self.assertEqual(self.budget.used, 1)
        self.assertEqual([p.name for p in self.ledger.parent.iterdir()], ["calls.json"])   # no temp file left

    def test_gives_up_after_five_tries_and_raises(self):
        calls = []

        def always(src, dst):
            calls.append(1)
            raise PermissionError("in use")

        with mock.patch("assemvio.budget.os.replace", always), mock.patch("assemvio.budget.time.sleep"):
            with self.assertRaises(PermissionError):
                self.budget.spend()
        self.assertEqual(len(calls), 5)
        self.assertEqual(list(self.ledger.parent.iterdir()), [])   # temp file cleaned up, ledger never written
