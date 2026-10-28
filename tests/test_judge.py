"""Second witness: the segmenter raises the first flag; only a Judge "mismatch" can raise the second."""
import unittest

import numpy as np

from knowforge.gate import ChangeGate
from knowforge.judge import Judge
from knowforge.loop import CheckLoop
from knowforge.observe import Observation, Seen
from knowforge.plan import Plan
from knowforge.verifier import StepVerifier
from tests.synth import H_MM, IDENTITY, W, board, vertical_in


class FakeJudge:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def judge(self, crop, slot, expected):
        self.calls.append((crop, slot, expected))
        return self.answer


def plan():
    return Plan.from_dict({"steps": [
        {"id": 1, "place": [{"slot": "T1", "part": "red wire"}], "verification": "visual"}]}, board())


WRONG = Observation({"T1": Seen("blue wire", 90)}, set())


class JudgeTest(unittest.TestCase):
    def test_fake_judge_satisfies_protocol(self):
        self.assertIsInstance(FakeJudge("match"), Judge)

    def test_first_flag_does_not_ask_the_judge(self):
        j = FakeJudge("mismatch")
        v = StepVerifier(plan(), 0, judge=j)
        self.assertEqual(v.update(WRONG).state, "VERIFYING")
        self.assertEqual(j.calls, [])

    def test_judge_mismatch_counts_at_the_judges_rates(self):
        # The judge's "mismatch" is the judge's evidence, so it moves the odds by r_J/a_J (4x here),
        # not by the segmenter's r/a (99x).
        j = FakeJudge("mismatch")
        v = StepVerifier(plan(), 0, judge=j, r_judge=0.8, a_judge=0.2)
        v.update(WRONG)
        odds_after_first = v.odds["T1"]
        v.update(WRONG)
        self.assertAlmostEqual(v.odds["T1"], odds_after_first * 0.8 / 0.2)
        self.assertEqual(len(j.calls), 1)
        _, slot, expected = j.calls[0]
        self.assertEqual((slot, expected.part), ("T1", "red wire"))

    def test_judge_mismatch_trace_to_fail_on_a_still_scene(self):
        # Real loop, default rates, frame never changes, judge always says mismatch.
        # odds: 0.001 -> x99 (segmenter) -> x9 -> x9 -> x9 (judge, r_J/a_J = 0.9/0.1)
        # P:            0.090              0.471  0.889  0.986  -> FAIL on the 3rd judge call.
        class Seg:
            def segment(self, frame):
                return [vertical_in("T1", "blue wire")]

        clock = [0.0]
        j = FakeJudge("mismatch")
        frame = np.zeros((H_MM, W, 3), np.uint8)
        loop = CheckLoop(ChangeGate(), Seg(), StepVerifier(plan(), 0, judge=j), board(), IDENTITY,
                         clock=lambda: clock[0])
        trace = []
        for t in range(10):
            clock[0] = float(t)
            verdict = loop.tick(frame)
            if verdict:
                trace.append((verdict.state, round(verdict.p_error["T1"], 3)))
            if verdict and verdict.state == "FAIL":
                break
        self.assertEqual(trace, [("VERIFYING", 0.09), ("VERIFYING", 0.471), ("VERIFYING", 0.889), ("FAIL", 0.986)])
        self.assertEqual(len(j.calls), 3)
        self.assertEqual(loop.rechecks, 3)   # within max_rechecks = 5

    def test_judge_match_is_clean_evidence_at_the_judges_rates(self):
        v = StepVerifier(plan(), 0, judge=FakeJudge("match"), r_judge=0.8, a_judge=0.2)
        v.update(WRONG)
        odds_after_first = v.odds["T1"]
        verdict = v.update(WRONG)
        self.assertNotEqual(verdict.state, "FAIL")
        self.assertAlmostEqual(v.odds["T1"], odds_after_first * (1 - 0.8) / (1 - 0.2))

    def test_judge_match_is_floored_at_the_prior(self):
        # A near-perfect judge would push odds far below the prior; the floor stops that.
        v = StepVerifier(plan(), 0, judge=FakeJudge("match"), r_judge=0.999, a_judge=0.001)
        v.update(WRONG)
        v.update(WRONG)
        self.assertAlmostEqual(v.odds["T1"], v.prior)

    def test_one_flag_then_judge_match_on_a_still_scene_reaches_pass(self):
        # The segmenter keeps misreading the same still frame; the judge keeps saying match.
        # Before: each match left the odds at P ~ 9%, so the step sat in VERIFYING until the
        # recheck budget ran out. Default judge rates, real loop, frame never changes.
        class Seg:
            def segment(self, frame):
                return [vertical_in("T1", "blue wire")]

        clock = [0.0]
        frame = np.zeros((H_MM, W, 3), np.uint8)
        loop = CheckLoop(ChangeGate(), Seg(), StepVerifier(plan(), 0, judge=FakeJudge("match")), board(),
                         IDENTITY, clock=lambda: clock[0])
        states = []
        for t in range(10):
            clock[0] = float(t)
            verdict = loop.tick(frame)
            if verdict:
                states.append(verdict.state)
        self.assertEqual(states[0], "VERIFYING")   # the one segmenter flag
        self.assertEqual(states[-1], "PASS")
        self.assertLessEqual(loop.rechecks, loop.max_rechecks)

    def test_judge_unsure_makes_slot_unknown(self):
        v = StepVerifier(plan(), 0, judge=FakeJudge("unsure"))
        p_after_first = v.update(WRONG).p_error["T1"]
        verdict = v.update(WRONG)
        self.assertEqual(verdict.state, "UNKNOWN")
        self.assertAlmostEqual(verdict.p_error["T1"], p_after_first)

    def test_judge_gets_the_slot_crop(self):
        j = FakeJudge("mismatch")
        v = StepVerifier(plan(), 0, judge=j)
        crops = {"T1": "crop-of-T1"}
        v.update(WRONG, crop_for=crops.get)
        v.update(WRONG, crop_for=crops.get)
        self.assertEqual(j.calls[0][0], "crop-of-T1")

    def test_loop_hands_the_judge_a_board_crop_of_the_slot(self):
        class Seg:
            def segment(self, frame):
                return [vertical_in("T1", "blue wire")]

        clock = [0.0]
        j = FakeJudge("mismatch")
        frame = np.zeros((H_MM, W, 3), np.uint8)
        loop = CheckLoop(ChangeGate(), Seg(), StepVerifier(plan(), 0, judge=j), board(), IDENTITY,
                         clock=lambda: clock[0])
        loop.tick(frame)
        clock[0] = 1.0
        loop.tick(frame)
        x0, y0, x1, y1 = board().slots["T1"]
        self.assertEqual(j.calls[0][0].shape, (y1 - y0, x1 - x0, 3))


if __name__ == "__main__":
    unittest.main()
