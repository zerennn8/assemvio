"""The N = 40 blind evaluation (eval/*_n40*, rounds_yellow.csv, cards.md, teach_plans.md) and its dry run.

Synthetic events only: no camera, no shape check, no model, no voice. Every file is written by eval/make_n40.py from the
seed on the first line of eval/schedule_n40.csv; the tests rebuild them from that seed and check the constraints."""
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from assemvio.board import Board
from assemvio.plan import Plan, validate_plan
from scripts.blind_eval import main, read_template

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
COLUMNS = ["round", "step", "planted", "mistake_type", "placed_terminal", "placed_colour", "verdict_on_screen",
           "t_wall", "notes"]
_spec = importlib.util.spec_from_file_location("make_n40", EVAL / "make_n40.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def rows(name):
    with open(EVAL / name, newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS, reader.fieldnames
        return list(reader)


def num(t):
    return int(t[1:])


def plans(rs):
    """{round: [terminal of step 1, step 2, ...]} from the correct (planted N) rows."""
    out = {}
    for r in rs:
        if r["planted"] == "N":
            out.setdefault(r["round"], []).append(r["placed_terminal"])
    return out


def seed():
    first = (EVAL / "schedule_n40.csv").read_text().splitlines()[0]
    assert first.startswith("# seed="), first
    return int(first.split("=")[1].split()[0].rstrip(","))


class FilesTests(unittest.TestCase):
    def test_every_file_is_what_the_recorded_seed_writes(self):
        for name, text in gen.build(seed()).items():
            self.assertEqual((EVAL / name).read_text(), text, name)


class N40Tests(unittest.TestCase):
    def setUp(self):
        self.rows = rows("blind_eval_template_n40.csv")
        self.plan = plans(self.rows)
        self.y = [r for r in self.rows if r["planted"] == "Y"]

    def test_40_rows_24_correct_16_planted_in_12_rounds(self):
        self.assertEqual(len(self.rows), 40)
        self.assertEqual(len(self.y), 16)
        self.assertEqual(sorted(self.plan), list("ABCDEFGHIJKL"))
        for letter in self.plan:
            got = [(r["step"], r["placed_colour"]) for r in self.rows if r["round"] == letter and r["planted"] == "N"]
            self.assertEqual(got, [("1", "red"), ("2", "blue")], letter)
        self.assertTrue(all(r["verdict_on_screen"] == r["t_wall"] == "" for r in self.rows))

    def test_the_mistake_mix(self):
        mix = {}
        for r in self.y:
            mix[r["mistake_type"]] = mix.get(r["mistake_type"], 0) + 1
        self.assertEqual(mix, {"adjacent": 8, "far": 3, "colour": 3, "swapped": 2})
        self.assertTrue(all((r["planted"] == "Y") == (r["mistake_type"] != "none") for r in self.rows))

    def test_terminals_t1_to_t7_and_no_two_rounds_share_a_plan(self):
        self.assertTrue(all(1 <= num(r["placed_terminal"]) <= 7 for r in self.rows))
        self.assertEqual(len({tuple(p) for p in self.plan.values()}), 12)
        self.assertTrue(all(p[0] != p[1] for p in self.plan.values()))

    def test_each_mistake_is_what_its_type_says(self):
        for r in self.y:
            want = self.plan[r["round"]][int(r["step"]) - 1]
            colour = "red" if r["step"] == "1" else "blue"
            d = abs(num(r["placed_terminal"]) - num(want))
            kind = r["mistake_type"]
            if kind == "adjacent":
                self.assertEqual((d, r["placed_colour"]), (1, colour), r)
            elif kind == "far":
                self.assertGreaterEqual(d, 3, r)
                self.assertEqual(r["placed_colour"], colour, r)
            elif kind == "colour":
                self.assertEqual((d, r["step"]), (0, "1"), r)
                self.assertNotEqual(r["placed_colour"], colour, r)
            else:   # swapped: blue into red's terminal at step 2 (red moved to blue's first)
                self.assertEqual((r["step"], r["placed_colour"], r["placed_terminal"]),
                                 ("2", "blue", self.plan[r["round"]][0]), r)

    def test_a_planted_mistake_never_targets_an_occupied_terminal(self):
        # step 1: the board is empty. step 2: red is in its terminal; a swap moves it out first.
        for r in self.y:
            if r["step"] == "2" and r["mistake_type"] != "swapped":
                self.assertNotEqual(r["placed_terminal"], self.plan[r["round"]][0], r)

    def test_mistakes_spread_across_rounds_and_steps(self):
        per = {}
        for r in self.y:
            per.setdefault((r["round"], r["step"]), 0)
            per[(r["round"], r["step"])] += 1
        self.assertTrue(all(v == 1 for v in per.values()), "at most one planted mistake per step")
        self.assertEqual({k[0] for k in per}, set("ABCDEFGHIJKL"), "every round has at least one")
        by_step = [sum(1 for k in per if k[1] == s) for s in ("1", "2")]
        self.assertTrue(all(n >= 6 for n in by_step), by_step)

    def test_each_planted_row_comes_right_before_its_correct_redo(self):
        for i, r in enumerate(self.rows):
            if r["planted"] == "Y":
                nxt = self.rows[i + 1]
                self.assertEqual((nxt["round"], nxt["step"], nxt["planted"]), (r["round"], r["step"], "N"))

    def test_the_schedule_names_the_plan_and_the_same_mistakes(self):
        lines = (EVAL / "schedule_n40.csv").read_text().splitlines()
        sched = list(csv.DictReader(lines[1:]))
        self.assertEqual(len(sched), 24)
        self.assertEqual({(s["round"], s["step"]): s["terminal"] for s in sched},
                         {(k, str(i + 1)): t for k, p in self.plan.items() for i, t in enumerate(p)})
        planted = [(s["round"], s["step"], s["mistake_type"], s["mistake_terminal"], s["mistake_colour"])
                   for s in sched if s["mistake_type"] != "none"]
        self.assertEqual(planted, [(r["round"], r["step"], r["mistake_type"], r["placed_terminal"],
                                    r["placed_colour"]) for r in self.y])


class YellowTests(unittest.TestCase):
    def test_four_rounds_of_three_steps_with_four_mistakes(self):
        rs = rows("rounds_yellow.csv")
        plan = plans(rs)
        self.assertEqual(sorted(plan), list("MNOP"))
        for letter in plan:
            got = [r["placed_colour"] for r in rs if r["round"] == letter and r["planted"] == "N"]
            self.assertEqual(got, ["red", "blue", "yellow"])
        self.assertEqual(len({tuple(p) for p in plan.values()}), 4)
        y = [r for r in rs if r["planted"] == "Y"]
        self.assertEqual(len(y), 4)
        self.assertEqual({r["round"] for r in y}, set("MNOP"))
        for r in y:
            k = int(r["step"])
            self.assertNotIn(r["placed_terminal"], plan[r["round"]][:k - 1], f"occupied: {r}")

    def test_yellow_rounds_stay_out_of_the_n40_file(self):
        self.assertFalse(any(r["placed_colour"] == "yellow" for r in rows("blind_eval_template_n40.csv")))


class CardTests(unittest.TestCase):
    def test_one_card_per_planted_mistake_in_round_order(self):
        text = (EVAL / "cards.md").read_text()
        heads = [line for line in text.splitlines() if line.startswith("## Round ")]
        planted = [r for r in rows("blind_eval_template_n40.csv") + rows("rounds_yellow.csv") if r["planted"] == "Y"]
        self.assertEqual(len(heads), len(planted))
        for head, r in zip(heads, planted):
            self.assertTrue(head.startswith(f"## Round {r['round']}, step {r['step']}: "), head)
            self.assertIn(f"the {r['placed_colour']} wire in terminal {num(r['placed_terminal'])}", head)

    def test_teach_plans_have_one_build_and_copy_line_per_round(self):
        text = (EVAL / "teach_plans.md").read_text()
        for letter in "ABCDEFGHIJKLMNOP":
            self.assertIn(f"Copy-Item config\\plan_learned.json eval\\plan_{letter}.json", text)
        for letter, p in plans(rows("blind_eval_template_n40.csv")).items():
            self.assertIn(f"red wire into terminal {num(p[0])}, then blue wire into terminal {num(p[1])}", text)


class PlanFileTests(unittest.TestCase):
    """eval/plan_<X>.json: written straight from the schedule, in the format learn mode saves."""
    WHY = {"red": "power", "blue": "ground", "yellow": "signal"}

    def test_each_round_plan_loads_validates_and_matches_its_schedule(self):
        board = Board.load(ROOT / "config" / "board_paper.json")
        every = {**plans(rows("blind_eval_template_n40.csv")), **plans(rows("rounds_yellow.csv"))}
        self.assertEqual(sorted(every), list("ABCDEFGHIJKLMNOP"))
        for letter, terminals in every.items():
            path = EVAL / f"plan_{letter}.json"
            d = json.loads(path.read_text())
            self.assertEqual(validate_plan(d), [], letter)
            plan = Plan.load(path, board)
            self.assertEqual([list(s.place) for s in plan.steps], [[t] for t in terminals], letter)
            for k, s in enumerate(d["steps"]):
                colour = ("red", "blue", "yellow")[k]
                self.assertEqual(s, {"id": k + 1, "instruction": f"{colour.capitalize()} wire into terminal "
                                     f"{num(terminals[k])}.", "place": [{"slot": terminals[k],
                                     "part": f"{colour} wire"}], "verification": "visual",
                                     "why": self.WHY[colour]}, letter)

    def test_plan_files_are_saved_as_learn_mode_saves_them(self):
        d = json.loads((EVAL / "plan_A.json").read_text())
        self.assertEqual((EVAL / "plan_A.json").read_text(), json.dumps(d, indent=1) + "\n")


class DryRunTests(unittest.TestCase):
    """Synthetic per-round logs: one check + one verdict event per row, in row order."""

    def run_summary(self, name, verdict_for):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rs = read_template(EVAL / name, include_unrun=True)
        paths, n = {}, 0
        for r in rs:
            p = paths.setdefault(r["round"], Path(tmp.name) / f"round_{r['round']}.jsonl")
            with open(p, "a") as f:
                for kind, payload in (("check", {"frame_id": f"f{n}"}), ("verdict", {"state": verdict_for(n, r),
                                                                                      "errors": []})):
                    f.write(json.dumps({"t_wall": f"2026-11-04T10:{n // 60:02d}:{n % 60:02d}.000",
                                        "t_monotonic": float(n), "session_id": f"s-{r['round']}",
                                        "step_id": r["step"], "kind": kind, "payload": payload}) + "\n")
            n += 1
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["summary", str(EVAL / name), "--round-logs", *[f"{k}={v}" for k, v in paths.items()]])
        return code, out.getvalue(), rs

    def test_all_12_rounds_join_and_the_numbers_print(self):
        # mistakes: every 4th one PASSes (missed), the rest FAIL. correct: the 10th and 20th FAIL, the rest PASS.
        seen = {"Y": 0, "N": 0}

        def verdict(n, r):
            mistake = r["placed"] != r["truth"]
            key = "Y" if mistake else "N"
            seen[key] += 1
            if mistake:
                return "PASS" if seen[key] % 4 == 0 else "FAIL"
            return "FAIL" if seen[key] % 10 == 0 else "PASS"

        code, text, rs = self.run_summary("blind_eval_template_n40.csv", verdict)
        self.assertEqual(code, 0, text)
        self.assertEqual(len({r["round"] for r in rs}), 12)
        self.assertNotIn("warning", text)
        self.assertIn("placements 40: real mistakes 16, correct 24", text)
        self.assertIn("caught 12, missed (PASS on a mistake) 4, false alarms 2", text)
        self.assertIn("r_J = 12/16 = 0.750", text)
        self.assertIn("a_J = 2/24 = 0.083", text)
        self.assertIn("r_J/a_J = 9.00", text)
        print("\n--- N40 dry run ---\n" + text)

    def test_the_yellow_rounds_summarise_on_their_own(self):
        code, text, _ = self.run_summary("rounds_yellow.csv", lambda n, r: "FAIL" if r["placed"] != r["truth"]
                                         else "PASS")
        self.assertEqual(code, 0, text)
        self.assertIn("placements 16: real mistakes 4, correct 12", text)
        self.assertIn("r_J = 4/4 = 1.000", text)


if __name__ == "__main__":
    unittest.main()
