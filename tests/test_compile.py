"""Plan from geometry: what appeared on the board between two "next" marks is that step's placement."""
import unittest

from knowforge.compile import compile_plan
from knowforge.observe import Observation, Seen
from knowforge.plan import Plan, PlanError
from tests.synth import board


def O(**slots):
    return Observation({s: Seen(p, 90) for s, p in slots.items()}, set())


# Expert's recording: red into T1, then tightens a screw (nothing visible changes), then blue into T3.
MARKS = [O(T1="red wire"), O(T1="red wire"), O(T1="red wire", T3="blue wire")]


class CompileTest(unittest.TestCase):
    def test_place_is_the_difference_between_marks(self):
        steps = compile_plan(MARKS)["steps"]
        self.assertEqual([s["id"] for s in steps], [1, 2, 3])
        self.assertEqual(steps[0]["place"], [{"slot": "T1", "part": "red wire"}])
        self.assertEqual(steps[2]["place"], [{"slot": "T3", "part": "blue wire"}])

    def test_no_change_step_is_human_verified(self):
        steps = compile_plan(MARKS)["steps"]
        self.assertEqual([s["verification"] for s in steps], ["visual", "human", "visual"])
        self.assertEqual(steps[1]["place"], [])

    def test_instructions_are_left_empty_for_spark(self):
        self.assertTrue(all(s["instruction"] == "" for s in compile_plan(MARKS)["steps"]))

    def test_output_passes_plan_validation(self):
        plan = Plan.from_dict(compile_plan(MARKS), board())
        self.assertEqual(set(plan.expected_after(2)), {"T1", "T3"})

    def test_baseline_parts_are_not_steps(self):
        steps = compile_plan([O(T1="red wire", T2="black wire")], baseline=O(T2="black wire"))["steps"]
        self.assertEqual(steps[0]["place"], [{"slot": "T1", "part": "red wire"}])

    def test_multiple_placements_in_one_step_are_sorted(self):
        steps = compile_plan([O(T3="blue wire", T1="red wire")])["steps"]
        self.assertEqual([p["slot"] for p in steps[0]["place"]], ["T1", "T3"])

    def test_swapped_part_is_caught_by_validation(self):
        # The expert pulled red out of T1 and put green in: the compiler reports it, the validator refuses it.
        out = compile_plan([O(T1="red wire"), O(T1="green wire")])
        with self.assertRaises(PlanError):
            Plan.from_dict(out, board())


if __name__ == "__main__":
    unittest.main()
