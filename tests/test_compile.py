"""Plan from geometry: what appeared on the board between two "next" marks is that step's placement."""
import unittest

from knowforge.compile import compile_plan
from knowforge.observe import Observation, Seen, observe
from knowforge.plan import Plan, PlanError
from knowforge.verifier import StepVerifier
from tests.synth import IDENTITY, board, det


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
        expert = [Observation({"T2": Seen("diode", 3.6, 3.6)}, set())]
        plan = Plan.from_dict(compile_plan(expert), board())

        # New hire puts the diode in turned 90 degrees: two flags, FAIL on orientation.
        v = StepVerifier(plan, 0)
        turned = Observation({"T2": Seen("diode", 92.0, 92.0)}, set())
        v.update(turned)
        verdict = v.update(turned)
        self.assertEqual(verdict.state, "FAIL")
        self.assertEqual(verdict.errors[0]["kind"], "orientation")

        # Same axis within tolerance, across the 0/180 wrap: passes.
        v = StepVerifier(plan, 0)
        same = Observation({"T2": Seen("diode", 176.0, 356.0)}, set())
        self.assertEqual([v.update(same).state for _ in range(3)], ["VERIFYING", "VERIFYING", "PASS"])

    def test_backwards_diode_fails(self):
        # Replaces the old known-gap test. The body mask is the same either way round, so the
        # undirected axis (mod 180) can't tell; the band's side of the body centroid can.
        body = det("diode", 40, 26, 60, 34)
        expert = observe([body, det("diode band", 54, 26, 57, 34)], IDENTITY, board())
        step = compile_plan([expert])["steps"][0]
        self.assertEqual(step["place"], [{"slot": "T2", "part": "diode", "orientation_deg": 0, "polarity_deg": 0}])

        plan = Plan.from_dict({"steps": [step]}, board())
        backwards = observe([body, det("diode band", 43, 26, 46, 34)], IDENTITY, board())
        self.assertEqual(backwards.occupied["T2"].theta_deg, expert.occupied["T2"].theta_deg)
        v = StepVerifier(plan, 0)
        v.update(backwards)
        verdict = v.update(backwards)
        self.assertEqual(verdict.state, "FAIL")
        self.assertEqual(verdict.errors[0]["kind"], "polarity")

        v = StepVerifier(plan, 0)   # and the right way round still passes
        self.assertEqual([v.update(expert).state for _ in range(3)][-1], "PASS")

    def test_unseen_polarity_mark_makes_the_step_human_with_a_warning(self):
        # The expert's band was hidden (finger, glare, face-down). Dropping polarity would let a
        # backwards diode pass on every later build, so the worker confirms it instead, and we say so.
        expert = observe([det("diode", 40, 26, 60, 34)], IDENTITY, board())   # no band mask
        out = compile_plan([O(T1="red wire"), expert])
        self.assertEqual(out["steps"][0]["verification"], "visual")
        self.assertEqual(out["steps"][1]["verification"], "human")
        self.assertEqual(out["steps"][1]["place"], [{"slot": "T2", "part": "diode", "orientation_deg": 0}])
        self.assertEqual(out["warnings"], [{"step": 2, "slot": "T2", "part": "diode",
                                            "kind": "polarity_mark_not_seen",
                                            "message": "diode band not seen in T2; worker must confirm polarity"}])

        # On a later build the camera still checks part and axis, but only the worker can PASS it.
        v = StepVerifier(Plan.from_dict(out, board()), 1)
        right = Observation({"T1": Seen("red wire", 90), "T2": Seen("diode", 0.0)}, set())
        self.assertEqual([v.update(right).state for _ in range(3)][-1], "UNKNOWN")
        v.confirm()
        self.assertEqual(v.update(right).state, "PASS")

    def test_no_warnings_when_every_mark_is_seen(self):
        expert = observe([det("diode", 40, 26, 60, 34), det("diode band", 54, 26, 57, 34)], IDENTITY, board())
        out = compile_plan([O(T1="red wire"), expert])
        self.assertEqual(out["warnings"], [])
        self.assertEqual([s["verification"] for s in out["steps"]], ["visual", "visual"])

    def test_swapped_part_is_caught_by_validation(self):
        # The expert pulled red out of T1 and put green in: the compiler reports it, the validator refuses it.
        out = compile_plan([O(T1="red wire"), O(T1="green wire")])
        with self.assertRaises(PlanError):
            Plan.from_dict(out, board())


if __name__ == "__main__":
    unittest.main()
