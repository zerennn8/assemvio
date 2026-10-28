import unittest
from pathlib import Path

from knowforge.board import Board
from knowforge.plan import Plan, PlanError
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
