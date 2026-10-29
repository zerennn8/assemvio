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
        self.keys, self.asked, self.frames, self.done, self.status, self.k = [], [], 0, False, "", 0

    def key(self, ch):
        self.keys.append(ch)

    def ask(self, question):
        self.asked.append(question)
        return "not sure"

    def frame(self, frame, view):
        self.frames += 1


class RunTests(unittest.TestCase):
    def drive(self, keys, frames=100):
        mentor, shown = FakeMentor(), []
        script = iter(keys)
        code = run(FakeCap(frames), FakeGate(), mentor, show=shown.append,
                   key=lambda: next(script, -1), status=lambda: "calls 0/20")
        return code, mentor, shown

    def test_n_and_r_reach_the_mentor_and_q_quits(self):
        code, mentor, shown = self.drive([-1, ord("n"), -1, ord("r"), ord("x"), ord("q"), ord("n")])
        self.assertEqual(code, 0)
        self.assertEqual(mentor.keys, ["n", "r"])   # x ignored; nothing after q
        self.assertEqual(mentor.frames, 6)            # every frame before q is offered to the mentor
        self.assertEqual(len(shown), 6)

    def test_question_mark_types_a_question_and_enter_asks_it(self):
        keys = [ord("?")] + [ord(c) for c in "whyy"] + [8, 13, ord("q")]     # 8 = Backspace, 13 = Enter
        code, mentor, _ = self.drive(keys)
        self.assertEqual(code, 0)
        self.assertEqual(mentor.asked, ["why"])
        self.assertEqual(mentor.keys, [])           # letters typed into the question are not commands

    def test_q_and_n_inside_a_question_are_text_and_esc_cancels_it(self):
        keys = [ord("?")] + [ord(c) for c in "now quit"] + [27, ord("n"), ord("q")]
        code, mentor, _ = self.drive(keys)
        self.assertEqual(code, 0)
        self.assertEqual(mentor.asked, [])          # Esc dropped the question instead of quitting
        self.assertEqual(mentor.keys, ["n"])

    def test_the_question_being_typed_is_shown(self):
        shown_status = []
        mentor, script = FakeMentor(), iter([ord("?"), ord("h"), ord("i"), -1, ord("q")])
        run(FakeCap(), FakeGate(), mentor, show=lambda img: None, key=lambda: next(script, -1),
            status=lambda: "", on_typing=shown_status.append)
        self.assertIn("hi", shown_status)

    def test_esc_quits(self):
        code, mentor, _ = self.drive([27])
        self.assertEqual(code, 0)

    def test_a_dead_camera_ends_with_an_error(self):
        code, _, _ = self.drive([], frames=3)
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
