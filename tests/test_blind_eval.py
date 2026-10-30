"""scripts/blind_eval.py: per-placement CSV log for the Nov 2 novice trial, and its summary. Synthetic logs only."""
import csv
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from assemvio.blind_eval import FIELDS, EvalLog, read_log, summarize
from scripts.blind_eval import main


def write(path, rows):
    log = EvalLog(path)
    for step, placed, truth, verdict, t in rows:
        log.log(step, placed, truth, verdict, t, timestamp="2026-11-02T10:00:00")


# 6 placements: 3 real mistakes (2 FAIL, 1 PASS = missed), 3 correct (1 FAIL = false alarm, 1 UNKNOWN, 1 PASS)
ROWS = [(1, "red wire@T3", "red wire@T2", "FAIL", 10.0),
        (1, "red wire@T2", "red wire@T2", "PASS", 5.0),
        (2, "red wire@T3", "blue wire@T3", "FAIL", 8.0),
        (2, "blue wire@T3", "blue wire@T3", "FAIL", 4.0),
        (3, "blue wire@T5", "blue wire@T4", "PASS", 6.0),
        (3, "blue wire@T4", "blue wire@T4", "UNKNOWN", 7.0)]


class BlindEvalTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "trial.csv"

    def tearDown(self):
        self.dir.cleanup()

    def test_log_writes_one_row_per_placement_under_one_header(self):
        write(self.path, ROWS[:2])
        write(self.path, ROWS[2:3])   # a second session appends, no second header
        with open(self.path, newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], list(FIELDS))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1], ["2026-11-02T10:00:00", "1", "red wire@T3", "red wire@T2", "FAIL", "10.0"])

    def test_summary_counts_and_rates(self):
        write(self.path, ROWS)
        s = summarize(read_log(self.path))
        self.assertEqual((s["placements"], s["real_mistakes"], s["correct"]), (6, 3, 3))
        self.assertEqual((s["caught"], s["missed"], s["false_alarms"]), (2, 1, 1))
        self.assertEqual((s["unknown_on_mistake"], s["unknown_on_correct"]), (0, 1))
        self.assertAlmostEqual(s["r_J"], 2 / 3)
        self.assertAlmostEqual(s["a_J"], 1 / 3)
        self.assertAlmostEqual(s["ratio"], 2.0)
        self.assertAlmostEqual(s["total_time_s"], 40.0)

    def test_no_false_alarms_gives_an_infinite_ratio_not_a_crash(self):
        write(self.path, [ROWS[0], ROWS[1]])
        s = summarize(read_log(self.path))
        self.assertEqual(s["a_J"], 0.0)
        self.assertTrue(math.isinf(s["ratio"]))

    def test_no_mistakes_and_no_false_alarms_has_no_ratio(self):
        write(self.path, [ROWS[1]])
        s = summarize(read_log(self.path))
        self.assertIsNone(s["r_J"])
        self.assertIsNone(s["ratio"])

    def test_summary_command_prints_raw_counts_rates_and_time(self):
        write(self.path, ROWS)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["summary", str(self.path)]), 0)
        text = out.getvalue()
        for want in ("placements 6", "caught 2", "false alarms 1", "r_J = 2/3 = 0.667", "a_J = 1/3 = 0.333",
                     "r_J/a_J = 2.00", "total time 40.0 s", "preliminary"):
            self.assertIn(want, text)

    def test_log_command_appends_a_row(self):
        main(["log", str(self.path), "--step", "1", "--placed", "red wire@T2", "--truth", "red wire@T2",
              "--verdict", "pass", "--time", "3.5"])
        rows = read_log(self.path)
        self.assertEqual((rows[0]["verdict"], rows[0]["time_s"]), ("PASS", 3.5))

    def test_unsure_never_counts_as_a_pass(self):
        write(self.path, [(1, "red wire@T3", "red wire@T2", "UNSURE", 3.0),
                          (1, "red wire@T2", "red wire@T2", "UNSURE", 3.0)])
        s = summarize(read_log(self.path))
        self.assertEqual((s["missed"], s["caught"], s["false_alarms"]), (0, 0, 0))
        self.assertEqual((s["unsure_on_mistake"], s["unsure_on_correct"]), (1, 1))
        self.assertEqual(s["passed"], 0)

    def test_an_unknown_verdict_word_is_refused(self):
        with self.assertRaises(ValueError):
            EvalLog(self.path).log(1, "a", "a", "MAYBE", 1.0)



class ScoreFrameTests(unittest.TestCase):
    """P2-9: the scorer looks at EVERY terminal in hardware.TERMINALS; an empty terminal that should be empty
    is a correct reading, not something skipped."""

    def test_every_terminal_is_scored_and_empty_equals_empty_is_correct(self):
        from assemvio import hardware
        from assemvio.blind_eval import score_frame
        got = score_frame({"T2": "red wire"}, {"T2": "red wire"})
        self.assertEqual(list(got), list(hardware.TERMINALS))
        self.assertEqual(set(got.values()), {"correct"})

    def test_missed_wrong_extra_unsure(self):
        from assemvio.blind_eval import score_frame
        got = score_frame(observed={"T3": "blue wire", "T5": "red wire", "T6": "red wire"},
                          truth={"T2": "red wire", "T3": "red wire", "T6": "red wire"}, unsure={"T6"})
        self.assertEqual((got["T2"], got["T3"], got["T5"], got["T6"], got["T1"]),
                         ("missed", "wrong", "extra", "unsure", "correct"))

    def test_the_table_counts_each_outcome(self):
        from assemvio.blind_eval import format_score_table, score_table
        frames = {"a.png": {"T2": "missed", "T3": "correct"}, "b.png": {"T2": "extra", "T3": "unsure"}}
        table = score_table(frames)
        self.assertEqual(table["missed"], 1)
        self.assertEqual(table["extra"], 1)
        self.assertEqual(table["unsure"], 1)
        self.assertEqual(table["terminals"], 4)
        text = format_score_table(frames)
        for word in ("missed", "wrong", "extra", "unsure", "a.png", "b.png"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
