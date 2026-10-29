"""scripts/mentor_demo.py's frame loop with a fake camera, gate, mentor, window and keyboard."""
import unittest

import numpy as np

from knowforge.mentor import View
from scripts.mentor_demo import run


class FakeCap:
    def __init__(self, frames=100):
        self.left = frames

    def read(self):
        self.left -= 1
        return (self.left >= 0), np.zeros((4, 4, 3), np.uint8)


class FakeGate:
    def assess(self, frame):
        return View(True, "clear")


class FakeMentor:
    def __init__(self):
        self.keys, self.frames, self.done, self.status, self.k = [], 0, False, "", 0

    def key(self, ch):
        self.keys.append(ch)

    def frame(self, frame, view):
        self.frames += 1


class RunTests(unittest.TestCase):
    def drive(self, keys, frames=100):
        mentor, shown = FakeMentor(), []
        script = iter(keys)
        code = run(FakeCap(frames), FakeGate(), mentor, show=shown.append,
                   key=lambda: next(script, -1), status=lambda: "calls 0/20")
        return code, mentor, shown

    def test_n_and_question_mark_reach_the_mentor_and_q_quits(self):
        code, mentor, shown = self.drive([-1, ord("n"), -1, ord("?"), ord("x"), ord("q"), ord("n")])
        self.assertEqual(code, 0)
        self.assertEqual(mentor.keys, ["n", "?"])   # x ignored; nothing after q
        self.assertEqual(mentor.frames, 6)            # every frame before q is offered to the mentor
        self.assertEqual(len(shown), 6)

    def test_esc_quits(self):
        code, mentor, _ = self.drive([27])
        self.assertEqual(code, 0)

    def test_a_dead_camera_ends_with_an_error(self):
        code, _, _ = self.drive([], frames=3)
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
