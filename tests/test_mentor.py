"""Mentor harness: templates, view gate (still + 4/4 markers + no hand), and the key-driven step loop.

No camera, no API: perceive and speak are fakes; the view gate runs on the rendered paper board and on the
one real photo (test_photos/01_baseline.png, red in T2 and blue in T3, no hand).
"""
import unittest
from pathlib import Path

import cv2
import numpy as np

from knowforge.board import Board
from knowforge.budget import BudgetExceeded
from knowforge.mentor import Mentor, Stillness, View, ViewGate, find_board, say_instruction
from knowforge.observe import Observation, Seen
from knowforge.plan import Plan
from knowforge.verifier import Verdict
from scripts import make_paper_board as mpb

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", BOARD)
READY, NOT_READY = View(True, "clear"), View(False, "settling")


def obs(**slots):
    """obs(T2="red wire") -> an Observation with those wires seen upright."""
    return Observation({s: Seen(p, 90.0) for s, p in slots.items()}, set())


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- words

class SayInstructionTests(unittest.TestCase):
    def test_new_step_uses_the_plan_instruction(self):
        self.assertEqual(say_instruction(PLAN.steps[0]), "Red wire into terminal 2.")

    def test_empty_instruction_is_written_from_the_placement(self):
        step = Plan.from_dict({"steps": [{"id": 1, "instruction": "", "verification": "visual",
                                          "place": [{"slot": "T3", "part": "blue wire"}]}]}, BOARD).steps[0]
        self.assertEqual(say_instruction(step), "Blue wire into terminal 3.")

    def test_pass(self):
        self.assertEqual(say_instruction(PLAN.steps[0], Verdict("PASS")), "Step 1 done.")

    E1 = {"T2": "red wire"}                       # after step 1
    E2 = {"T2": "red wire", "T3": "blue wire"}    # after step 2

    def fail(self, step, expected, *errors, missing=()):
        v = Verdict("FAIL", errors=[{"slot": s, "kind": k, "expected": expected.get(s), "observed": o}
                                    for s, k, o in errors], missing=list(missing), expected=expected)
        return say_instruction(PLAN.steps[step], v)

    def test_the_oct_28_scene_is_one_move_into_the_empty_slot(self):
        # Red in T3 and blue in T4 at step 2: T2 is empty and is where the red wire belongs.
        self.assertEqual(self.fail(1, self.E2, ("T3", "wrong_part", "red wire"), ("T4", "unexpected", "blue wire"),
                                   missing=["T2"]), "Move red wire from terminal 3 to 2.")

    def test_a_part_with_no_place_yet_comes_out(self):
        self.assertEqual(self.fail(0, self.E1, ("T3", "unexpected", "blue wire")), "Take blue wire out of terminal 3.")

    def test_a_wrong_part_with_nowhere_to_go_names_the_right_one(self):
        self.assertEqual(self.fail(0, self.E1, ("T2", "wrong_part", "blue wire")), "Terminal 2 needs the red wire.")

    def test_turned_parts(self):
        self.assertEqual(self.fail(0, self.E1, ("T2", "orientation", 0)), "Turn the part in terminal 2.")

    def test_incomplete_names_the_empty_slot_and_its_part(self):
        v = Verdict("INCOMPLETE", missing=["T2"], expected=self.E2)
        self.assertEqual(say_instruction(PLAN.steps[1], v), "Terminal 2 is empty: add red wire.")

    def test_unknown_and_unsettled_say_not_sure(self):
        self.assertEqual(say_instruction(PLAN.steps[0], Verdict("UNKNOWN", reason="can't see: T2")),
                         "Not sure: clear terminal 2, press n.")
        self.assertEqual(say_instruction(PLAN.steps[0], Verdict("VERIFYING")), "Not sure yet. Press n again.")

    def test_every_fix_is_one_action_of_at_most_8_words(self):
        said = [self.fail(1, self.E2, ("T3", "wrong_part", "red wire"), missing=["T2"]),
                self.fail(0, self.E1, ("T6", "unexpected", "battery holder")),
                self.fail(1, self.E2, ("T3", "wrong_part", "battery holder")),
                self.fail(0, self.E1, ("T2", "polarity", 180)),
                say_instruction(PLAN.steps[1], Verdict("INCOMPLETE", missing=["T2", "T3"], expected=self.E2)),
                say_instruction(PLAN.steps[0], Verdict("UNKNOWN", reason="can't see: T2, T3")),
                say_instruction(PLAN.steps[0], Verdict("UNKNOWN", reason="camera can't verify this step")),
                say_instruction(PLAN.steps[0], Verdict("VERIFYING"))]
        for s in said:
            self.assertLessEqual(len(s.split()), 8, s)
            self.assertEqual(s.count("."), 1 if "yet" not in s else 2, s)   # one sentence, one action


# ---------------------------------------------------------------- view gate

GREEN = (40, 170, 40)


def page_frame(block_at=(59, 74), angle_deg=0.0):
    """The rendered letter page as a BGR "camera frame" with the green 53 x 18 mm block, its back-left
    corner at block_at (board mm), turned by angle_deg; block_at None leaves it off."""
    gray, _ = mpb.build_page()
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if block_at is not None:
        a = np.radians(angle_deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        o = np.array(block_at, float)
        corners = [o, o + 53 * u, o + 53 * u + 18 * n, o + 18 * n]
        cv2.fillPoly(frame, [np.array([board_px(frame, *c) for c in corners], np.int32)], GREEN)
    return frame


def board_px(frame, x_mm, y_mm):
    """Image px of a board-mm point in a rendered page frame (markers only are needed)."""
    _, H = find_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BOARD)
    p = H @ np.array([x_mm, y_mm, 1.0])
    return int(p[0] / p[2]), int(p[1] / p[2])


class StillnessTests(unittest.TestCase):
    def test_still_time_grows_and_resets_on_motion(self):
        clock, s = Clock(), None
        s = Stillness(clock=clock)
        a = np.full((90, 160, 3), 120, np.uint8)
        b = a.copy()
        b[20:70, 40:120] = 30
        self.assertEqual(s.update(a), 0.0)
        clock.t = 0.6
        self.assertAlmostEqual(s.update(a), 0.6)
        clock.t = 1.2
        self.assertEqual(s.update(b), 0.0)      # something moved
        clock.t = 2.0
        self.assertAlmostEqual(s.update(b), 0.8)

    def test_sensor_noise_is_still(self):
        clock, rng = Clock(), np.random.default_rng(0)
        s = Stillness(clock=clock)
        base = np.full((1080, 1920, 3), 150, np.int16)
        s.update(np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8))
        clock.t = 1.0
        self.assertAlmostEqual(s.update(np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)),
                               1.0)


class ViewGateTests(unittest.TestCase):
    def assess_still(self, frame):
        clock = Clock()
        gate = ViewGate(BOARD, clock=clock)
        first = gate.assess(frame)
        clock.t = 1.1
        return first, gate.assess(frame)

    def test_ready_only_after_a_second_still(self):
        first, later = self.assess_still(page_frame())
        self.assertFalse(first.ready)
        self.assertIn("settling", first.reason)
        self.assertTrue(later.ready, later.reason)

    def test_a_hidden_marker_blocks(self):
        frame = page_frame()
        x, y = board_px(frame, *BOARD.markers[2])
        cv2.circle(frame, (x, y), 60, (40, 40, 40), -1)
        _, view = self.assess_still(frame)
        self.assertFalse(view.ready)
        self.assertEqual(view.reason, "markers 3/4 visible")

    def test_a_hand_blocks(self):
        frame = page_frame()
        # A 25 x 60 mm skin-toned "finger" reaching in from the front edge toward the strip, clear of the markers.
        p0, p1 = board_px(frame, 105, 100), board_px(frame, 130, 160)
        cv2.rectangle(frame, p0, p1, (120, 150, 210), -1)
        _, view = self.assess_still(frame)
        self.assertFalse(view.ready)
        self.assertEqual(view.reason, "hand in view")

    def test_wires_are_not_a_hand(self):
        frame = page_frame()
        for x, color in ((72, (40, 40, 220)), (77, (220, 80, 40))):
            cv2.line(frame, board_px(frame, x, 90), board_px(frame, x + 30, 165), color, 18)  # ~2 mm wide
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)

    def test_a_moved_block_is_not_a_hand(self):
        # Slid 20 mm and turned 10 deg: the gate ignores the block where it is now, not the printed outline.
        _, view = self.assess_still(page_frame(block_at=(70, 98), angle_deg=-10))
        self.assertTrue(view.ready, view.reason)

    def test_no_block_blocks(self):
        _, view = self.assess_still(page_frame(block_at=None))
        self.assertFalse(view.ready)
        self.assertEqual(view.reason, "terminal block not found")

    def test_moved_block_real_photo_is_ready(self):
        frame = cv2.imread(str(ROOT / "test_photos" / "02_block_moved.png"), cv2.IMREAD_COLOR)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)

    def test_real_photo_is_ready(self):
        # The one real frame: 4/4 markers, two wires, the green block, no hand.
        frame = cv2.imread(str(ROOT / "test_photos" / "01_baseline.png"), cv2.IMREAD_COLOR)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)


# ---------------------------------------------------------------- mentor loop

class FakePerceive:
    """Plays back Observations (or exceptions); each call is one would-be paid SAM call."""

    def __init__(self, events, *results):
        self.events, self.results, self.calls = events, list(results), 0

    def __call__(self, frame):
        self.calls += 1
        self.events.append("SAM")
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, Exception):
            raise item
        return item


class MentorTests(unittest.TestCase):
    def make(self, *results):
        self.events = []
        self.perceive = FakePerceive(self.events, *results)
        m = Mentor(PLAN, perceive=self.perceive, speak=self.events.append, cue=lambda: self.events.append("TICK"))
        m.start()
        return m

    def run_frames(self, m, n=10, view=READY):
        for _ in range(n):
            m.frame("frame", view)

    def said(self):
        return [e for e in self.events if e not in ("SAM", "TICK")]

    def test_start_says_step_one(self):
        self.make(obs())
        self.assertEqual(self.events, ["Red wire into terminal 2."])

    def test_nothing_is_checked_without_n(self):
        m = self.make(obs(T2="red wire"))
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 0)

    def test_check_waits_for_a_clear_view(self):
        m = self.make(obs(T2="red wire"))
        m.key("n")
        self.run_frames(m, view=NOT_READY)
        self.assertEqual(self.perceive.calls, 0)
        m.frame("frame", READY)
        self.assertEqual(self.perceive.calls, 1)

    def test_a_tick_starts_every_sam_call_and_nothing_is_said(self):
        # Builder, Oct 29: a short tick, played in parallel with the SAM call, replaces the spoken "Checking.".
        m = self.make(obs(T2="red wire"))
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.events.count("TICK"), self.events.count("SAM"))
        for i, e in enumerate(self.events):
            if e == "SAM":
                self.assertEqual(self.events[i - 1], "TICK")
        self.assertNotIn("Checking.", self.events)

    def press_n(self, m):
        m.key("n")
        self.run_frames(m)

    def test_one_press_is_at_most_two_looks(self):
        # Builder, Oct 29: max 1 recheck per n press. pass_frames = 3, so a clean step is not done yet.
        m = self.make(obs(T2="red wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)
        self.assertEqual(self.said()[-1], "Not sure yet. Press n again.")
        self.assertEqual(m.k, 0)

    def test_clean_step_passes_on_the_second_press_and_says_the_next_step(self):
        m = self.make(obs(T2="red wire"))
        self.press_n(m)
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 3)   # pass_frames = 3: 2 looks, then 1 on the second press
        self.assertEqual(self.said()[-2:], ["Step 1 done.", "Blue wire into terminal 3."])
        self.assertEqual(m.k, 1)

    def test_full_run_through_both_steps(self):
        m = self.make(obs(T2="red wire"))
        self.press_n(m)
        self.press_n(m)
        self.perceive.results = [obs(T2="red wire", T3="blue wire")]
        self.press_n(m)
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 6)
        self.assertEqual(self.said()[-2:], ["Step 2 done.", "All steps done."])
        self.assertTrue(m.done)
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 6)   # nothing left to check

    def test_wrong_wire_fails_and_says_the_fix(self):
        m = self.make(obs(T2="blue wire"))
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 2)   # one flag -> VERIFYING -> one recheck -> FAIL
        self.assertEqual(self.said()[-1], "Terminal 2 needs the red wire.")
        self.assertEqual(m.k, 0)

    def test_each_press_gets_its_own_recheck(self):
        # flag, clean: VERIFYING after 2 looks, so it stops; the next press may look twice again.
        m = self.make(obs(T2="blue wire"), obs(T2="red wire"), obs(T2="red wire"), obs(T2="red wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)
        self.assertTrue(self.said()[-1].startswith("Not sure"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 4)

    def test_empty_slot_says_what_is_missing_without_rechecking(self):
        m = self.make(obs())
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "Terminal 2 is empty: add red wire.")

    def test_question_repeats_the_instruction_without_a_check(self):
        m = self.make(obs())
        m.key("?")
        self.run_frames(m)
        self.assertEqual(self.said(), ["Red wire into terminal 2.", "Red wire into terminal 2."])
        self.assertEqual(self.perceive.calls, 0)

    def test_out_of_budget_is_said_not_raised(self):
        m = self.make(BudgetExceeded("SAM 3.1 refused: 20 of 20 calls already used today"))
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "I can't check: today's API calls are used up.")

    def test_a_failed_check_is_said_not_raised(self):
        m = self.make(RuntimeError("paper normalization skipped this photo"))
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "I couldn't check that. Press n to try again.")


if __name__ == "__main__":
    unittest.main()
