"""Plan from geometry: what appeared on the board between two "next" marks is that step's placement."""
import unittest

from knowforge.compile import compile_plan
from knowforge.observe import Observation, Seen
from knowforge.plan import Plan, PlanError
from knowforge.verifier import StepVerifier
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

    def test_orientation_is_recorded_for_rigid_parts_only(self):
        # A diode's body is rigid, so its measured axis means something; a wire's bends with routing.
        marks = [Observation({"T1": Seen("red wire", 37.2)}, set()),
                 Observation({"T1": Seen("red wire", 81.0), "T2": Seen("diode", 3.6)}, set())]
        steps = compile_plan(marks)["steps"]
        self.assertEqual(steps[0]["place"], [{"slot": "T1", "part": "red wire"}])
        self.assertEqual(steps[1]["place"], [{"slot": "T2", "part": "diode", "orientation_deg": 4}])

    def test_recorded_orientation_is_checked_on_the_next_build(self):
        expert = [Observation({"T2": Seen("diode", 3.6)}, set())]
        plan = Plan.from_dict(compile_plan(expert), board())

        # New hire puts the diode in turned 90 degrees: two flags, FAIL on orientation.
        v = StepVerifier(plan, 0)
        turned = Observation({"T2": Seen("diode", 92.0)}, set())
        v.update(turned)
        verdict = v.update(turned)
        self.assertEqual(verdict.state, "FAIL")
        self.assertEqual(verdict.errors[0]["kind"], "orientation")

        # Same axis within tolerance, across the 0/180 wrap: passes.
        v = StepVerifier(plan, 0)
        same = Observation({"T2": Seen("diode", 176.0)}, set())
        self.assertEqual([v.update(same).state for _ in range(3)], ["VERIFYING", "VERIFYING", "PASS"])

    def test_known_gap_reversed_polarity_is_not_caught(self):
        # Orientation is the mask's undirected long axis (mod 180), so a diode put in backwards
        # looks identical to one put in right. This test pins the gap so it can't be claimed away;
        # catching polarity needs a directed cue (e.g. the band), which nothing measures yet.
        plan = Plan.from_dict(compile_plan([Observation({"T2": Seen("diode", 0.0)}, set())]), board())
        v = StepVerifier(plan, 0)
        backwards = Observation({"T2": Seen("diode", 0.0)}, set())   # same mask, so the same theta
        self.assertEqual([v.update(backwards).state for _ in range(3)][-1], "PASS")

    def test_swapped_part_is_caught_by_validation(self):
        # The expert pulled red out of T1 and put green in: the compiler reports it, the validator refuses it.
        out = compile_plan([O(T1="red wire"), O(T1="green wire")])
        with self.assertRaises(PlanError):
            Plan.from_dict(out, board())


if __name__ == "__main__":
    unittest.main()
