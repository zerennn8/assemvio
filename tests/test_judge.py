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

    def test_judge_mismatch_confirms_fail(self):
        j = FakeJudge("mismatch")
        v = StepVerifier(plan(), 0, judge=j)
        v.update(WRONG)
        self.assertEqual(v.update(WRONG).state, "FAIL")
        self.assertEqual(len(j.calls), 1)
        _, slot, expected = j.calls[0]
        self.assertEqual((slot, expected.part), ("T1", "red wire"))

    def test_judge_match_vetoes_the_second_flag(self):
        v = StepVerifier(plan(), 0, judge=FakeJudge("match"))
        p_after_first = v.update(WRONG).p_error["T1"]
        verdict = v.update(WRONG)
        self.assertNotEqual(verdict.state, "FAIL")
        self.assertAlmostEqual(verdict.p_error["T1"], p_after_first)   # flag dropped: odds unchanged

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
        self.assertEqual(loop.tick(frame).state, "FAIL")
        x0, y0, x1, y1 = board().slots["T1"]
        self.assertEqual(j.calls[0][0].shape, (y1 - y0, x1 - x0, 3))


if __name__ == "__main__":
    unittest.main()
