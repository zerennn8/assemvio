"""eval/blind_eval_template.csv and its dry run through scripts/blind_eval.py summary --round-logs.

Synthetic events only: no camera, no shape check, no model. The synthetic logs follow the Nov 2 schedule (rounds A-E).
A row joins the verdict event with the same position in its round's log file: order, not wall time."""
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


def filled_rows(with_log_fields=False):
    """The template's rows. By default exactly as the template has them (t_wall and verdict_on_screen blank: they
    come from the log). with_log_fields=True also types in verdict_on_screen and t_wall, as an observer might."""
    with open(TEMPLATE, newline="") as f:
        rows = list(csv.DictReader(f))
    if with_log_fields:
        for i, (r, v) in enumerate(zip(rows, VERDICTS)):
            r["verdict_on_screen"] = v
            r["t_wall"] = (START + timedelta(seconds=30 * i)).isoformat(timespec="milliseconds")
    return rows


def write_csv(path, rows, columns=COLUMNS):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def event(kind, i, step, round_, payload, wall):
    return json.dumps({"t_wall": wall.isoformat(timespec="milliseconds"), "t_monotonic": 100.0 + 30 * i,
                       "session_id": f"session-{round_}", "step_id": step, "kind": kind, "payload": payload})


def write_round_logs(directory, verdicts=VERDICTS, backwards=False):
    """One JSONL per round (a check event, then a verdict event, per row of that round), as the mentor writes
    them. Returns {round letter: path}. backwards writes each round's verdict times running backwards, so only
    order can pair them with rows."""
    per_round = {}
    for i, ((letter, step, *_), v) in enumerate(zip(SCHEDULE, verdicts)):
        per_round.setdefault(letter, []).append((i, step, v))
    paths = {}
    for letter, items in per_round.items():
        paths[letter] = Path(directory) / f"round_{letter}.jsonl"
        with open(paths[letter], "w") as f:
            for n, (i, step, v) in enumerate(items):
                wall = START + timedelta(seconds=(-30 * n if backwards else 30 * i))
                f.write(event("check", i, step, letter, {"frame_id": f"f{i}"}, wall - timedelta(seconds=2)) + "\n")
                f.write(event("verdict", i, step, letter, {"state": v, "errors": []}, wall) + "\n")
    return paths


def round_args(paths):
    return ["--round-logs", *[f"{k}={v}" for k, v in paths.items()]]


class TemplateTests(unittest.TestCase):
    def test_the_columns_and_the_16_scheduled_rows(self):
        with open(TEMPLATE, newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, COLUMNS)
            rows = list(reader)
        self.assertEqual(len(rows), 16)
        self.assertEqual([(r["round"], int(r["step"]), r["planted"], r["mistake_type"], r["placed_terminal"],
                           r["placed_colour"]) for r in rows], SCHEDULE)
        # verdict_on_screen and t_wall are optional: left blank, they are filled from the round's log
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
    def filled(self, with_log_fields=True, columns=COLUMNS):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "filled.csv"
        write_csv(path, filled_rows(with_log_fields), columns)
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

    def test_rows_with_neither_t_wall_nor_verdict_are_unrun_unless_all_are_asked_for(self):
        self.assertEqual(read_template(TEMPLATE), [])
        every = read_template(TEMPLATE, include_unrun=True)
        self.assertEqual(len(every), 16)
        self.assertEqual([r["round"] for r in every], [c[0] for c in SCHEDULE])

    def test_the_t_wall_and_verdict_columns_may_be_missing_altogether(self):
        path = self.filled(False, columns=[c for c in COLUMNS if c not in ("t_wall", "verdict_on_screen")])
        self.assertEqual(len(read_template(path, include_unrun=True)), 16)


class RoundLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.csv = self.dir / "run.csv"
        write_csv(self.csv, filled_rows())

    def summary(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["summary", str(self.csv), *args])
        return code, out.getvalue()

    def test_row_k_joins_the_kth_verdict_in_its_rounds_file(self):
        code, text = self.summary(*round_args(write_round_logs(self.dir)))
        self.assertEqual(code, 0, text)
        self.assertIn("placements 16: real mistakes 6, correct 10", text)
        self.assertIn("caught 4, missed (PASS on a mistake) 1, false alarms 1", text)
        self.assertIn("UNKNOWN on a mistake 0, on a correct placement 1", text)
        self.assertIn("UNSURE on a mistake 1, on a correct placement 1", text)
        self.assertIn("r_J = 4/6 = 0.667", text)
        self.assertIn("a_J = 1/10 = 0.100", text)
        self.assertNotIn("warning", text)

    def test_order_joins_not_time(self):
        # verdict times written backwards within each round: a time join would pair them wrongly
        code, text = self.summary(*round_args(write_round_logs(self.dir, backwards=True)))
        self.assertEqual(code, 0, text)
        self.assertIn("r_J = 4/6 = 0.667", text)
        self.assertIn("a_J = 1/10 = 0.100", text)

    def test_the_log_wins_over_a_typed_verdict_and_the_difference_is_said(self):
        rows = filled_rows(with_log_fields=True)
        rows[1]["verdict_on_screen"] = "PASS"   # the log has FAIL there (row 2, A step 2)
        write_csv(self.csv, rows)
        code, text = self.summary(*round_args(write_round_logs(self.dir)))
        self.assertIn("r_J = 4/6 = 0.667", text)
        self.assertIn("warning: round A row 2: verdict_on_screen says PASS, the log says FAIL; using the log", text)

    def test_a_round_whose_counts_differ_is_listed_side_by_side_and_skipped(self):
        paths = write_round_logs(self.dir)
        lines = paths["D"].read_text().splitlines()
        paths["D"].write_text("\n".join(lines[:-2]) + "\n")   # D has 4 rows but only 3 verdicts now
        code, text = self.summary(*round_args(paths))
        self.assertEqual(code, 0, text)
        self.assertIn("warning: round D: 4 rows but 3 verdicts; round skipped", text)
        self.assertIn("1  step 1  red wire@T6", text)   # the side-by-side listing, row k on the left
        self.assertIn("(no verdict)", text)
        self.assertIn("placements 12: real mistakes 4, correct 8", text)   # D's 4 rows (2 mistakes) are out

    def test_a_round_with_no_log_and_no_typed_verdicts_is_left_out(self):
        paths = write_round_logs(self.dir)
        del paths["E"]
        code, text = self.summary(*round_args(paths))
        self.assertIn("placements 13:", text)

    def test_a_log_for_a_round_the_csv_does_not_have_is_said(self):
        paths = write_round_logs(self.dir)
        paths["Z"] = paths["A"]
        _, text = self.summary(*round_args(paths))
        self.assertIn("warning: --round-logs names round Z, which the CSV does not have", text)

    def test_a_step_that_differs_from_the_events_step_is_said_but_still_joined(self):
        paths = write_round_logs(self.dir)
        lines = paths["A"].read_text().splitlines()
        lines[1] = lines[1].replace('"step_id": 1', '"step_id": 9')   # A's first verdict
        paths["A"].write_text("\n".join(lines) + "\n")
        _, text = self.summary(*round_args(paths))
        self.assertIn("warning: round A row 1: step 1 but the log's verdict is for step 9", text)
        self.assertIn("placements 16:", text)

    def test_a_template_with_events_and_no_round_logs_is_refused(self):
        code, text = self.summary("--events", str(self.dir / "x.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("--round-logs", text)

    def test_a_malformed_round_log_argument_is_refused(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            main(["summary", str(self.csv), "--round-logs", "A"])

    def test_the_blank_template_summarises_to_zero_without_crashing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["summary", str(TEMPLATE)]), 0)
        self.assertIn("placements 0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
