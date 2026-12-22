"""assemvio/perf.py: ms timings and p50/p95."""
import unittest

from assemvio.perf import Timings


class TimingsTest(unittest.TestCase):
    def test_timed_records_ms_and_report_gives_p50_p95(self):
        t = iter([0.0, 0.010, 1.0, 1.030])   # two calls: 10 ms and 30 ms
        tm = Timings(clock=lambda: next(t))
        for _ in range(2):
            with tm.timed("shape"):
                pass
        n, p50, p95, mx = tm.report()["shape"]
        self.assertEqual(n, 2)
        self.assertAlmostEqual(p50, 20.0, places=6)
        self.assertAlmostEqual(p95, 29.0, places=6)
        self.assertAlmostEqual(mx, 30.0, places=6)

    def test_wrap_times_each_call_and_returns_its_value(self):
        t = iter([0.0, 0.005])
        tm = Timings(clock=lambda: next(t))
        self.assertEqual(tm.wrap("speak", lambda x: x + 1)(1), 2)
        self.assertEqual(tm.report()["speak"][0], 1)

    def test_table_is_markdown(self):
        tm = Timings()
        tm.add("render", 4.0)
        self.assertIn("| render | 1 | 4.0 | 4.0 | 4.0 |", tm.table())


if __name__ == "__main__":
    unittest.main()
