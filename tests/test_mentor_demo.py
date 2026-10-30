"""scripts/mentor_demo.py's frame loop with a fake camera, gate, mentor, window and keyboard."""
import unittest

import numpy as np

from assemvio.mentor import View
from assemvio.vision.mentor_view import run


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
        self.message = ""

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


class FakeLearner:
    def __init__(self, ok=True):
        self.ok, self.narrations, self.starts, self.cancelled, self.showing = ok, [], 0, 0, []

    def start(self, frame, view):
        self.starts += 1
        return self.ok

    def finish(self, narration):
        self.narrations.append(narration)

    def cancel(self):
        self.cancelled += 1


class LearnKeyTests(unittest.TestCase):
    def drive(self, keys, learner):
        mentor, script = FakeMentor(), iter(keys)
        code = run(FakeCap(), FakeGate(), mentor, show=lambda img: None, key=lambda: next(script, -1),
                   status=lambda: "", learner=learner)
        return code, mentor

    def test_l_looks_then_the_typed_narration_goes_to_the_learner(self):
        learner = FakeLearner()
        keys = [ord("L")] + [ord(c) for c in "red in 2, then blue"] + [13, ord("q")]
        code, mentor = self.drive(keys, learner)
        self.assertEqual(code, 0)
        self.assertEqual(learner.narrations, ["red in 2, then blue"])
        self.assertEqual((mentor.keys, mentor.asked), ([], []))   # narration letters are not commands

    def test_lower_case_l_works_and_enter_on_nothing_still_finishes(self):
        learner = FakeLearner()
        self.drive([ord("l"), 13, ord("q")], learner)
        self.assertEqual(learner.narrations, [""])

    def test_an_unsure_look_does_not_start_typing(self):
        learner = FakeLearner(ok=False)
        code, mentor = self.drive([ord("L"), ord("n"), ord("q")], learner)
        self.assertEqual((learner.starts, learner.narrations, mentor.keys), (1, [], ["n"]))

    def test_esc_cancels_the_narration(self):
        learner = FakeLearner()
        code, mentor = self.drive([ord("L"), ord("x"), 27, ord("q")], learner)
        self.assertEqual((code, learner.cancelled, learner.narrations), (0, 1, []))

    def test_learned_plan_lines_are_drawn_big_in_the_middle(self):
        from assemvio.vision.mentor_view import render
        frame = np.zeros((1080, 1920, 3), np.uint8)
        plain = render(frame, View(True, "clear"), FakeMentor(), lambda: "")
        img = render(frame, View(True, "clear"), FakeMentor(), lambda: "",
                     plan_lines=["1. Red wire into terminal 2.", "2. Blue wire into terminal 3."])
        mid = slice(img.shape[0] // 4, 3 * img.shape[0] // 4)
        self.assertGreater(int((img[mid] != plain[mid]).any(axis=2).sum()), 2000)


class OverlayTests(unittest.TestCase):
    """render() draws the detected block outline and T1-T8 at each hole on the live view."""

    def setUp(self):
        from assemvio.block import Block, BlockPose
        self.block = Block.load()
        self.H_board2img = np.diag([5.0, 5.0, 1.0])                  # board mm -> camera px: 5 px/mm, no offset
        self.pose = BlockPose(np.array([64.0, 92.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                              self.block.body_length_mm, 18.0, 0.0, None)

    def shown(self, view):
        from assemvio.vision.mentor_view import render
        frame = np.zeros((1080, 1920, 3), np.uint8)
        return render(frame, view, FakeMentor(), lambda: "", block=self.block)

    def near(self, img, x_mm, y_mm, r=12):
        x, y = round(x_mm * 5 * 0.5), round(y_mm * 5 * 0.5)    # 5 px/mm, shown at 960 / 1920
        return img[y - r:y + r, x - r:x + r]

    def test_labels_sit_at_each_hole_and_the_outline_at_the_block(self):
        img = self.shown(View(True, "clear", self.H_board2img, self.pose))
        for i in range(1, self.block.holes + 1):
            c = self.pose.hole_center(i, self.block) + 4 * self.pose.n      # labels just in front of the holes
            self.assertTrue(self.near(img, *c).any(), f"T{i}")
        self.assertTrue(self.near(img, 64 + 20, 92 - 18, 3).any())          # the body's back edge

    def test_nothing_is_drawn_without_a_pose(self):
        img = self.shown(View(False, "markers 3/4 visible"))
        c = self.pose.hole_center(4, self.block) + 4 * self.pose.n
        self.assertFalse(self.near(img, *c).any())

    def test_not_sure_is_drawn_in_red(self):
        from dataclasses import replace
        img = self.shown(View(False, "block ends not sure", self.H_board2img, replace(self.pose, ok=False, anchor="not sure")))
        patch = self.near(img, 64 + 20, 92 - 18, 3)
        self.assertGreater(int(patch[..., 2].max()), int(patch[..., 1].max()))   # red outline, not green


class MessageTests(unittest.TestCase):
    """The last words said are drawn big across the bottom, readable from arm's length."""

    def test_the_message_is_drawn_big_at_the_bottom(self):
        from assemvio.vision.mentor_view import render
        mentor = FakeMentor()
        mentor.message = "Step 2 done early. Now red wire into terminal 2."
        img = render(np.zeros((1080, 1920, 3), np.uint8), View(True, "clear"), mentor, lambda: "")
        bottom = img[img.shape[0] // 2:]
        rows = np.where((bottom > 200).all(axis=2).any(axis=1))[0]
        self.assertGreater(len(rows), 0)
        self.assertGreaterEqual(rows.max() - rows.min(), 28)    # status lines are ~15 px tall; this is twice that
        cols = np.where((bottom > 200).all(axis=2).any(axis=0))[0]
        self.assertLessEqual(cols.max(), img.shape[1] - 1)      # fits: wrapped, not cut off at the edge

    def test_no_message_draws_nothing_at_the_bottom(self):
        from assemvio.vision.mentor_view import render
        img = render(np.zeros((1080, 1920, 3), np.uint8), View(True, "clear"), FakeMentor(), lambda: "")
        self.assertFalse(img[img.shape[0] // 2:].any())


if __name__ == "__main__":
    unittest.main()
