"""The shared paid-call ledger: assemvio/budget.py."""
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from assemvio import budget
from assemvio.budget import BudgetExceeded, DailyBudget

DAY = "2026-10-28"


def _today():
    return DAY


def _reserve_many(ledger, n, cap):
    """One process's share of the race: n reserve() calls on the shared ledger -> (succeeded, refused)."""
    b = DailyBudget(cap, ledger, today=_today)
    ok = refused = 0
    for _ in range(n):
        try:
            b.reserve()
            ok += 1
        except BudgetExceeded:
            refused += 1
    return ok, refused


class DailyBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = Path(tmp.name) / "calls.json"

    def budget(self, max_calls=3, day=DAY):
        return DailyBudget(max_calls, self.ledger, today=lambda: day)

    def test_reserve_counts_before_the_request_and_stops_at_the_cap(self):
        b = self.budget(max_calls=2)
        b.reserve()
        b.reserve()
        with self.assertRaises(BudgetExceeded):
            b.reserve()
        self.assertEqual(b.used, 2)

    def test_there_is_no_refund(self):
        # a request that failed may still be billed, so its reservation stays spent
        self.assertFalse(hasattr(self.budget(), "refund"))

    def test_days_are_counted_apart(self):
        self.budget(day="2026-10-27").reserve()
        self.assertEqual(self.budget(day="2026-10-28").used, 0)
        self.assertEqual(json.loads(self.ledger.read_text()), {"2026-10-27": 1})

    def test_write_is_a_temp_file_then_os_replace(self):
        with mock.patch.object(budget.os, "replace", wraps=os.replace) as replace:
            self.budget().reserve()
        (src, dst), _ = replace.call_args
        self.assertEqual(Path(dst), self.ledger)
        self.assertEqual(Path(src).parent, self.ledger.parent)
        self.assertEqual([p.name for p in self.ledger.parent.iterdir() if p.suffix == ".tmp"], [])

    def test_two_processes_never_overspend(self):
        # 2 processes x 30 reserve() against cap 50: exactly 50 succeed, 10 raise BudgetExceeded.
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            results = pool.starmap(_reserve_many, [(self.ledger, 30, 50)] * 2)
        self.assertEqual((sum(r[0] for r in results), sum(r[1] for r in results)), (50, 10))
        self.assertEqual(self.budget(max_calls=50).used, 50)

    def test_threads_never_read_a_half_written_ledger(self):
        # Was 2 PytestUnhandledThreadExceptionWarning in test_voice's thread test: one thread's `used` read
        # calls.json while another thread's write_text had just truncated it -> JSONDecodeError at char 0.
        import threading
        errors, b = [], self.budget(max_calls=100)

        def work():
            try:
                for _ in range(25):
                    b.reserve()
                    b.used
            except Exception as e:
                errors.append(e)
        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((errors, b.used), ([], 100))


if __name__ == "__main__":
    unittest.main()
