"""eval/blind_eval_template.csv and its dry run through scripts/blind_eval.py summary --events.

Synthetic events only: no camera, no SAM, no Spark. The synthetic log follows the Nov 2 schedule (rounds A-E)."""
import csv
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

from scripts.blind_eval import main, read_template

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "eval" / "blind_eval_template.csv"
COLUMNS = ["round", "step", "planted", "mistake_type", "placed_terminal", "placed_colour", "verdict_on_screen",
           "t_wall", "notes"]
# round, step, planted, type, terminal, colour: the schedule, in order
SCHEDULE = [
    ("A", 1, "N", "none", "T2", "red"), ("A", 2, "Y", "adjacent", "T4", "blue"), ("A", 2, "N", "none", "T3", "blue"),
    ("B", 1, "Y", "adjacent", "T2", "red"), ("B", 1, "N", "none", "T1", "red"), ("B", 2, "N", "none", "T4", "blue"),
    ("C", 1, "Y", "colour", "T5", "blue"), ("C", 1, "N", "none", "T5", "red"), ("C", 2, "N", "none", "T6", "blue"),
    ("D", 1, "Y", "far", "T6", "red"), ("D", 1, "N", "none", "T3", "red"),
    ("D", 2, "Y", "adjacent", "T1", "blue"), ("D", 2, "N", "none", "T2", "blue"),
    ("E", 1, "N", "none", "T2", "red"), ("E", 2, "Y", "adjacent", "T6", "blue"), ("E", 2, "N", "none", "T5", "blue"),
]
# what the synthetic run shows on screen, row by row: 6 mistakes (4 caught, 1 UNSURE, 1 missed) and 10 correct
# placements (1 false alarm, 1 UNKNOWN, 1 UNSURE, 7 PASS)
VERDICTS = ["PASS", "FAIL", "PASS", "FAIL", "PASS", "PASS", "UNSURE", "PASS", "UNKNOWN",
            "FAIL", "FAIL", "PASS", "PASS", "UNSURE", "FAIL", "PASS"]
START = datetime(2026, 11, 2, 10, 0, 0)


def filled_rows():
    """The template's rows with t_wall and verdict_on_screen filled in as the synthetic run."""
    with open(TEMPLATE, newline="") as f:
        rows = list(csv.DictReader(f))
    for i, (r, v) in enumerate(zip(rows, VERDICTS)):
        r["verdict_on_screen"] = v
        r["t_wall"] = (START + timedelta(seconds=30 * i)).isoformat(timespec="milliseconds")
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def write_events(path, rows, shift_s=0.4):
    """A check then a verdict per row, in events.py's format, one session per round; verdict a little after t_wall."""
    with open(path, "w") as f:
        for i, r in enumerate(rows):
            sid = f"session-{r['round']}"
            t = datetime.fromisoformat(r["t_wall"]) + timedelta(seconds=shift_s)
            for kind, dt, payload in (("check", -2.0, {"frame_id": f"f{i}"}),
                                      ("verdict", 0.0, {"state": r["verdict_on_screen"], "errors": []})):
                f.write(json.dumps({"t_wall": (t + timedelta(seconds=dt)).isoformat(timespec="milliseconds"),
                                    "t_monotonic": 100.0 + 30 * i + dt, "session_id": sid, "step_id": int(r["step"]),
                                    "kind": kind, "payload": payload}) + "\n")


class TemplateTests(unittest.TestCase):
    def test_the_columns_and_the_16_scheduled_rows(self):
        with open(TEMPLATE, newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, COLUMNS)
            rows = list(reader)
        self.assertEqual(len(rows), 16)
        self.assertEqual([(r["round"], int(r["step"]), r["planted"], r["mistake_type"], r["placed_terminal"],
                           r["placed_colour"]) for r in rows], SCHEDULE)
        self.assertTrue(all(r["verdict_on_screen"] == r["t_wall"] == r["notes"] == "" for r in rows))
        self.assertEqual(sum(r["planted"] == "Y" for r in rows), 6)

    def test_planted_rows_name_their_mistake_and_correct_rows_do_not(self):
        with open(TEMPLATE, newline="") as f:
            for r in csv.DictReader(f):
                self.assertEqual(r["planted"] == "Y", r["mistake_type"] != "none", r)

    def test_the_template_is_tracked_not_ignored(self):
        out = subprocess.run(["git", "check-ignore", str(TEMPLATE)], cwd=ROOT, capture_output=True)
        self.assertEqual(out.returncode, 1, "eval/blind_eval_template.csv must not be gitignored")


class ReadTemplateTests(unittest.TestCase):
    def filled(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "filled.csv"
        write_csv(path, filled_rows())
        return path

    def test_truth_is_the_plan_for_planted_rows_and_the_placement_for_correct_ones(self):
        rows = read_template(self.filled())
        self.assertEqual(len(rows), 16)
        self.assertEqual((rows[1]["placed"], rows[1]["truth"]), ("blue wire@T4", "blue wire@T3"))   # A: adjacent
        self.assertEqual((rows[6]["placed"], rows[6]["truth"]), ("blue wire@T5", "red wire@T5"))    # C: colour
        self.assertEqual((rows[9]["placed"], rows[9]["truth"]), ("red wire@T6", "red wire@T3"))     # D: far
        self.assertEqual(rows[2]["placed"], rows[2]["truth"])
        for r, (_, _, planted, *_rest) in zip(rows, SCHEDULE):
            self.assertEqual(r["placed"] != r["truth"], planted == "Y")

    def test_unrun_rows_are_left_out(self):
        self.assertEqual(read_template(TEMPLATE), [])


class DryRunTests(unittest.TestCase):
    def run_summary(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        csv_path, events = Path(d.name) / "run.csv", Path(d.name) / "events.jsonl"
        rows = filled_rows()
        write_csv(csv_path, rows)
        write_events(events, rows)
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["summary", str(csv_path), "--events", str(events)])
        return code, out.getvalue()

    def test_the_summary_prints_raw_counts_rates_and_unsure_apart_from_unknown(self):
        code, text = self.run_summary()
        self.assertEqual(code, 0, text)
        self.assertIn("placements 16: real mistakes 6, correct 10", text)
        self.assertIn("caught 4, missed (PASS on a mistake) 1, false alarms 1", text)
        self.assertIn("UNKNOWN on a mistake 0, on a correct placement 1", text)
        self.assertIn("UNSURE on a mistake 1, on a correct placement 1", text)
        self.assertIn("r_J = 4/6 = 0.667", text)
        self.assertIn("a_J = 1/10 = 0.100", text)
        self.assertNotIn("no logged verdict", text)

    def test_the_blank_template_summarises_to_zero_without_crashing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["summary", str(TEMPLATE)]), 0)
        self.assertIn("placements 0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
