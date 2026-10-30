import unittest
from pathlib import Path

from assemvio.board import Board
from assemvio.plan import Plan, PlanError
from tests.synth import board

ROOT = Path(__file__).resolve().parent.parent


def step(i, place, verification="visual"):
    return {"id": i, "instruction": "", "place": [{"slot": s, "part": p} for s, p in place],
            "verification": verification}


class PlanTest(unittest.TestCase):
    def test_example_plan_loads(self):
        plan = Plan.load(ROOT / "config" / "plan_example.json", Board.load(ROOT / "config" / "board.json"))
        self.assertEqual(len(plan.steps), 3)

    def test_expected_state_accumulates(self):
        plan = Plan.from_dict({"steps": [step(1, [("T1", "red wire")]), step(2, [("T3", "blue wire")])]}, board())
        self.assertEqual(set(plan.expected_after(0)), {"T1"})
        self.assertEqual(set(plan.expected_after(1)), {"T1", "T3"})

    def test_rejects_unknown_slot(self):
        with self.assertRaises(PlanError):
            Plan.from_dict({"steps": [step(1, [("T9", "red wire")])]}, board())

    def test_rejects_double_filled_slot(self):
        with self.assertRaises(PlanError):
            Plan.from_dict({"steps": [step(1, [("T1", "red wire")]), step(2, [("T1", "blue wire")])]}, board())

    def test_rejects_bad_verification(self):
        with self.assertRaises(PlanError):
            Plan.from_dict({"steps": [step(1, [], "vibes")]}, board())

    def test_rejects_malformed_and_empty(self):
        with self.assertRaises(PlanError):
            Plan.from_dict({"steps": [{"id": 1}]}, board())
        with self.assertRaises(PlanError):
            Plan.from_dict({"steps": []}, board())


if __name__ == "__main__":
    unittest.main()


GOOD = {"steps": [{"id": 1, "instruction": "Red wire into terminal 2.", "verification": "visual",
                   "place": [{"slot": "T2", "part": "red wire", "orientation_deg": 90}]},
                  {"id": 2, "instruction": "Tighten.", "verification": "human", "place": []}]}


def with_(path, value, plan=GOOD):
    """A deep copy of plan with one field replaced: path like ("steps", 0, "place", 0, "part")."""
    import copy
    d = copy.deepcopy(plan)
    target = d
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    return d


class ValidatePlanTests(unittest.TestCase):
    """P2-5: validate_plan(plan) -> list of errors; it never raises. One test per rule."""

    def setUp(self):
        from assemvio.plan import validate_plan
        self.v = validate_plan

    def test_a_good_plan_has_no_errors(self):
        self.assertEqual(self.v(GOOD), [])

    def test_never_raises_on_garbage(self):
        for junk in (None, [], "plan", 3, {"steps": None}, {"steps": [None, 5]}, {"steps": [{"place": [None]}]},
                     {"steps": [{"id": 1, "place": [{"slot": None, "part": 4, "orientation_deg": "x"}]}]}):
            errors = self.v(junk)
            self.assertIsInstance(errors, list)
            self.assertTrue(errors, junk)

    def test_rejects_nan(self):
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "orientation_deg"), float("nan"))))
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "polarity_deg"), float("nan"))))

    def test_rejects_inf(self):
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "orientation_deg"), float("inf"))))
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "polarity_deg"), float("-inf"))))

    def test_rejects_an_empty_part_name(self):
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "part"), "")))
        self.assertTrue(self.v(with_(("steps", 0, "place", 0, "part"), "   ")))

    def test_rejects_duplicate_step_ids(self):
        self.assertTrue(self.v(with_(("steps", 1, "id"), 1)))

    def test_rejects_wrong_types(self):
        for path, value in ((("steps", 0, "id"), "1"), (("steps", 0, "id"), True), (("steps", 0, "instruction"), 5),
                            (("steps", 0, "place"), {"slot": "T2"}), (("steps", 0, "verification"), "eyes"),
                            (("steps", 0, "place", 0, "slot"), 2), (("steps", 0, "place", 0, "part"), None),
                            (("steps", 0, "place", 0, "orientation_deg"), "90"),
                            (("steps", 0, "place", 0, "orientation_deg"), True), (("steps",), [])):
            self.assertTrue(self.v(with_(path, value)), (path, value))

    def test_rejects_terminals_outside_the_schema(self):
        for slot in ("T0", "T9", "T99", "S1", "t2", ""):
            self.assertTrue(self.v(with_(("steps", 0, "place", 0, "slot"), slot)), slot)

    def test_rejects_colours_outside_the_allowed_set(self):
        for part in ("purple wire", "white wire", "orange wire", "wire"):
            self.assertTrue(self.v(with_(("steps", 0, "place", 0, "part"), part)), part)
        for part in ("red wire", "blue wire", "yellow wire", "diode"):
            self.assertEqual(self.v(with_(("steps", 0, "place", 0, "part"), part)), [], part)

    def test_black_and_green_cannot_be_verified_on_this_rig(self):
        for colour in ("black", "green"):
            errs = self.v(with_(("steps", 0, "place", 0, "part"), f"{colour} wire"))
            self.assertEqual(len(errs), 1, colour)
            self.assertIn(f"Colour {colour} can't be verified on this rig.", errs[0])

    def test_every_error_is_listed_not_just_the_first(self):
        bad = with_(("steps", 0, "place", 0, "part"), "", with_(("steps", 1, "id"), 1))
        self.assertGreaterEqual(len(self.v(bad)), 2)


class EveryPlanSourceIsValidatedTests(unittest.TestCase):
    def test_a_plan_file(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plan.json"
            p.write_text(json.dumps(with_(("steps", 0, "place", 0, "orientation_deg"), float("nan"))))
            with self.assertRaises(PlanError):
                Plan.load(p, Board.load(ROOT / "config" / "board_paper.json"))

    def test_spark_and_glimmer_compile(self):
        # compile_text.compile_plan is the one path for both backends (ASSEMVIO_COMPILER=spark|glimmer).
        # Duplicate ids must be caught before the canonical form renumbers them away.
        import json
        from types import SimpleNamespace
        from assemvio.compile_text import compile_plan
        bad = with_(("steps", 1, "id"), 1)
        ask = lambda messages, image=None, json_schema=None: SimpleNamespace(text=json.dumps(bad), data=bad)
        with self.assertRaises(PlanError) as e:
            compile_plan("red into 2, tighten", Board.load(ROOT / "config" / "board_paper.json"), ask=ask)
        self.assertIn("duplicate", str(e.exception))
