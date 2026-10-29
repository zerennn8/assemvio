import unittest

from knowforge.observe import Observation, Seen
from knowforge.plan import Plan
from knowforge.verifier import StepVerifier
from tests.synth import board


def plan(verification="visual", orientation=None):
    return Plan.from_dict({"steps": [
        {"id": 1, "place": [{"slot": "T1", "part": "red wire", "orientation_deg": orientation}],
         "verification": verification}]}, board())


def obs(occupied=None, occluded=()):
    return Observation({s: Seen(p, t) for s, (p, t) in (occupied or {}).items()}, set(occluded))


RIGHT = obs({"T1": ("red wire", 90)})
WRONG = obs({"T1": ("blue wire", 90)})


class VerifierTest(unittest.TestCase):
    def test_pass_after_consecutive_clean_checks(self):
        v = StepVerifier(plan(), 0, pass_frames=3)
        self.assertEqual([v.update(RIGHT).state for _ in range(3)], ["VERIFYING", "VERIFYING", "PASS"])

    def test_fail_needs_two_flags(self):
        v = StepVerifier(plan(), 0)
        self.assertEqual(v.update(WRONG).state, "VERIFYING")
        second = v.update(WRONG)
        self.assertEqual(second.state, "FAIL")
        self.assertEqual(second.errors[0]["kind"], "wrong_part")

    def test_verdict_carries_what_belongs_where(self):
        # E_k by part name, so the words for a fix can say where a misplaced part goes (mentor.say_instruction).
        two = Plan.from_dict({"steps": [
            {"id": 1, "place": [{"slot": "T1", "part": "red wire"}], "verification": "visual"},
            {"id": 2, "place": [{"slot": "T2", "part": "blue wire"}], "verification": "visual"}]}, board())
        self.assertEqual(StepVerifier(two, 1).update(obs()).expected, {"T1": "red wire", "T2": "blue wire"})

    def test_recovers_after_fix(self):
        v = StepVerifier(plan(), 0)
        v.update(WRONG)
        v.update(WRONG)
        states = [v.update(RIGHT).state for _ in range(6)]
        self.assertEqual(states[-1], "PASS")

    def test_empty_expected_slot_is_incomplete(self):
        self.assertEqual(StepVerifier(plan(), 0).update(obs()).state, "INCOMPLETE")

    def test_occlusion_is_unknown(self):
        self.assertEqual(StepVerifier(plan(), 0).update(obs(occluded=["T1"])).state, "UNKNOWN")

    def test_wrong_orientation_fails(self):
        v = StepVerifier(plan(orientation=90), 0)
        sideways = obs({"T1": ("red wire", 0)})
        v.update(sideways)
        verdict = v.update(sideways)
        self.assertEqual(verdict.state, "FAIL")
        self.assertEqual(verdict.errors[0]["kind"], "orientation")

    def test_long_clean_history_does_not_hide_new_error(self):
        # Without the odds floor, 50 clean checks push odds so low that two flags can't reach FAIL.
        v = StepVerifier(plan(), 0)
        for _ in range(50):
            v.update(RIGHT)
        v.update(WRONG)
        self.assertEqual(v.update(WRONG).state, "FAIL")

    def test_human_step_waits_for_confirmation(self):
        v = StepVerifier(plan("human"), 0)
        for _ in range(3):
            verdict = v.update(RIGHT)
        self.assertEqual(verdict.state, "UNKNOWN")
        v.confirm()
        self.assertEqual(v.update(RIGHT).state, "PASS")


if __name__ == "__main__":
    unittest.main()
