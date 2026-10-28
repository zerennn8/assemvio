"""CheckLoop: a still scene must still reach a verdict even though the change gate goes quiet."""
import unittest

import numpy as np

from knowforge.gate import ChangeGate
from knowforge.loop import CheckLoop
from knowforge.plan import Plan
from knowforge.verifier import StepVerifier
from tests.synth import H_MM, IDENTITY, W, board, vertical_in

FPS = 30


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeSegmenter:
    def __init__(self, detections):
        self.detections, self.calls = detections, 0

    def segment(self, frame):
        self.calls += 1
        return list(self.detections)


def plan():
    return Plan.from_dict({"steps": [
        {"id": 1, "place": [{"slot": "T1", "part": "red wire"}], "verification": "visual"},
        {"id": 2, "place": [{"slot": "T3", "part": "blue wire"}], "verification": "visual"}]}, board())


def make_loop(detections, k=0, **kw):
    clock, seg = FakeClock(), FakeSegmenter(detections)
    loop = CheckLoop(ChangeGate(), seg, StepVerifier(plan(), k), board(), IDENTITY, clock=clock, **kw)
    return loop, clock, seg


STILL = np.zeros((H_MM, W, 3), np.uint8)   # the camera sees the same frame forever


def run(loop, clock, seconds):
    """Feed the same frame at 30 fps; return the verdicts of the checks that actually ran."""
    verdicts = []
    for _ in range(int(seconds * FPS)):
        v = loop.tick(STILL)
        if v is not None:
            verdicts.append((round(clock.t, 2), v.state))
        clock.t += 1 / FPS
    return verdicts


class CheckLoopTest(unittest.TestCase):
    def test_gate_alone_sends_one_frame(self):
        # The deadlock: after the first frame the gate never fires again on a still scene.
        gate = ChangeGate()
        self.assertEqual(sum(gate.changed(STILL) for _ in range(90)), 1)

    def test_still_wrong_placement_reaches_fail(self):
        loop, clock, _ = make_loop([vertical_in("T1", "blue wire")])
        states = [s for _, s in run(loop, clock, 3)]
        self.assertEqual(states[0], "VERIFYING")
        self.assertEqual(states[-1], "FAIL")

    def test_still_correct_scene_reaches_pass(self):
        loop, clock, _ = make_loop([vertical_in("T1", "red wire")])
        states = [s for _, s in run(loop, clock, 4)]
        self.assertEqual(states, ["VERIFYING", "VERIFYING", "PASS"])

    def test_rechecks_wait_recheck_s(self):
        loop, clock, _ = make_loop([vertical_in("T1", "red wire")], recheck_s=1.0)
        times = [t for t, _ in run(loop, clock, 2.5)]
        self.assertEqual(len(times), 3)
        self.assertGreaterEqual(times[1] - times[0], 1.0 - 1e-6)
        self.assertGreaterEqual(times[2] - times[1], 1.0 - 1e-6)

    def test_rechecks_are_capped_per_step(self):
        # Nothing placed: INCOMPLETE forever. One gated check, then at most max_rechecks forced ones.
        loop, clock, seg = make_loop([], max_rechecks=5)
        run(loop, clock, 20)
        self.assertEqual(seg.calls, 1 + 5)

    def test_no_recheck_after_a_final_state(self):
        loop, clock, seg = make_loop([vertical_in("T1", "red wire")])
        run(loop, clock, 10)
        self.assertEqual(seg.calls, 3)   # VERIFYING, VERIFYING, PASS, then silence

    def test_set_step_resets_the_budget(self):
        loop, clock, seg = make_loop([vertical_in("T1", "red wire")], max_rechecks=5)
        run(loop, clock, 10)
        loop.set_step(StepVerifier(plan(), 1))   # step 2 expects T3, still empty -> INCOMPLETE
        before = seg.calls
        run(loop, clock, 20)
        self.assertEqual(seg.calls - before, 1 + 5)   # one check on entering the step, then 5 rechecks


if __name__ == "__main__":
    unittest.main()
