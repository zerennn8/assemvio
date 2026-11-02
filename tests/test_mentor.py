"""Mentor harness: templates, view gate (still + 4/4 markers + no hand), and the key-driven step loop.

No camera, no API: perceive and speak are fakes; the view gate runs on the rendered paper board and on the
one real photo (test_photos/01_baseline.png, red in T2 and blue in T3, no hand).
"""
import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from assemvio.answer import answer
from assemvio.board import Board
from assemvio.block import BlockUnsure
from assemvio.budget import BudgetExceeded
from assemvio.crosscheck import Look
from assemvio.mentor import Mentor, Stillness, View, ViewGate, find_board, say_instruction
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan
from assemvio.verifier import Verdict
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

    def test_a_disagreement_left_after_the_recheck_names_the_terminal(self):
        # Builder, Oct 29: instead of looping VERIFYING, point the worker at the terminal.
        v = Verdict("VERIFYING", reason="SAM and colour disagree: T2")
        self.assertEqual(say_instruction(PLAN.steps[0], v), "Not sure about terminal 2. Check it.")
        v = Verdict("VERIFYING", reason="SAM and colour disagree: T3, T5")
        self.assertEqual(say_instruction(PLAN.steps[1], v), "Not sure about terminal 3. Check it.")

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


def page_frame(block_at=(59, 74), angle_deg=0.0, body=43.0, latch=5.0):
    """The rendered letter page as a BGR "camera frame" with the green block as the camera sees it: a full-depth
    body (`body` mm x 18 mm, back-left corner at block_at, board mm, turned by angle_deg) and the narrow latch
    tab past its far end. block_at None leaves it off."""
    gray, _ = mpb.build_page()
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if block_at is not None:
        a = np.radians(angle_deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        o = np.array(block_at, float)
        parts = [(0, body, 0, 18)] + ([(body, body + latch, 6, 10)] if latch else [])
        for a0, a1, n0, n1 in parts:
            corners = [o + a0 * u + n0 * n, o + a1 * u + n0 * n, o + a1 * u + n1 * n, o + a0 * u + n1 * n]
            cv2.fillPoly(frame, [np.array([board_px(frame, *c) for c in corners], np.int32)], GREEN)
    return frame


def board_px(frame, x_mm, y_mm):
    """Image px of a board-mm point in a rendered page frame (markers only are needed)."""
    _, H_board2img = find_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BOARD)
    p = H_board2img @ np.array([x_mm, y_mm, 1.0])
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

    def test_the_block_pose_is_reported_every_frame_for_the_live_view(self):
        # Builder, Oct 29: hole labels on the live view, so a shifted numbering shows before n is pressed.
        clock = Clock()
        view = ViewGate(BOARD, clock=clock).assess(page_frame())
        self.assertFalse(view.ready)                       # still settling...
        self.assertIsNotNone(view.H_board2img)                       # ...but the markers and the block are already known
        self.assertTrue(view.pose.ok, view.pose.anchor)

    def test_zoomed_out_blocks_with_its_own_reason(self):
        # LX-6: the 4 markers measure px/mm per frame; below MIN_RHO_EFF (3.3) the view is not clear.
        small = cv2.resize(page_frame(), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)   # ~2.9 px/mm
        _, view = self.assess_still(small)
        self.assertFalse(view.ready)
        self.assertEqual(view.reason, "Camera zoomed out: fix zoom")
        self.assertTrue(view.zoomed_out)
        self.assertAlmostEqual(view.px_per_mm, 2.94, delta=0.1)
        ok = cv2.resize(page_frame(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)         # ~4.7 px/mm
        _, view = self.assess_still(ok)
        self.assertTrue(view.ready, view.reason)
        self.assertFalse(view.zoomed_out)

    def test_zoomed_out_shows_at_once_even_while_settling(self):
        small = cv2.resize(page_frame(), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        first, _ = self.assess_still(small)
        self.assertEqual(first.reason, "Camera zoomed out: fix zoom")

    def test_a_baseline_edge_width_turns_marker_scale_into_effective_scale(self):
        # rho_eff = rho * baseline_w / w (rig.rig_report): a digital zoom adds pixels without detail.
        from assemvio.vision.rig import edge_width, _find_markers
        frame = page_frame()
        w, _ = edge_width(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), _find_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        clock = Clock()
        gate = ViewGate(BOARD, clock=clock, baseline_w=w * 0.2)    # 11.8 px/mm * 0.2 = 2.35 effective
        self.assertTrue(gate.assess(frame).zoomed_out)
        self.assertFalse(ViewGate(BOARD, clock=Clock(), baseline_w=w).assess(frame).zoomed_out)

    def test_dim_paper_is_reported_but_does_not_block(self):
        # LX-5: paper reading ~75 needs a gain of 2.5 (limit 2.2): colour will abstain; the status bar says so.
        dim = (page_frame() * 0.3).astype(np.uint8)
        _, view = self.assess_still(dim)
        self.assertTrue(view.dim)
        _, bright = self.assess_still(page_frame())
        self.assertFalse(bright.dim)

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

    def test_block_ends_not_sure_blocks_before_any_sam_call(self):
        # A 53 mm full-depth body with no latch: 10 mm off L and nothing vouches for the far end.
        _, view = self.assess_still(page_frame(body=53.0, latch=0.0))
        self.assertEqual((view.ready, view.reason), (False, "block ends not sure"))

    def test_moved_block_real_photo_is_ready(self):
        frame = cv2.imread(str(ROOT / "test_photos" / "02_block_moved.png"), cv2.IMREAD_COLOR)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)

    def test_lamp_falloff_at_the_board_edge_is_not_a_hand(self):
        # Oct 29 live run: paper at the board's x = 0 edge read ~60 levels under the paper target, so the gate
        # saw a ragged 200-580 mm2 "not paper" band there and sometimes said "hand in view".
        frame = page_frame().astype(np.float32)
        x0, _ = board_px(page_frame(), 0, 0)
        x1, _ = board_px(page_frame(), 35, 0)
        ramp = np.clip((np.arange(frame.shape[1]) - x0) / (x1 - x0), 0, 1) * 0.5 + 0.5    # half as bright at the edge
        frame = (frame * ramp[None, :, None]).astype(np.uint8)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)

    def test_oct29_live_run_frames_have_no_hand(self):
        names = sorted(f.name for f in (ROOT / "test_photos").glob("oct29_140*.png"))   # the 14:05 run
        self.assertEqual(len(names), 7)
        for name in names:
            with self.subTest(name=name):
                _, view = self.assess_still(cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR))
                self.assertTrue(view.ready, view.reason)

    def test_todays_edge_shadow_photo_is_ready(self):
        frame = cv2.imread(str(ROOT / "test_photos" / "04_edge_shadow.png"), cv2.IMREAD_COLOR)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)

    def blob(self, x0, y0, x1, y1):
        frame = page_frame()
        cv2.rectangle(frame, board_px(frame, x0, y0), board_px(frame, x1, y1), (120, 150, 210), -1)
        return self.assess_still(frame)[1]

    def test_a_thin_elongated_object_is_never_a_hand(self):
        # 7 mm wide (a wire with its shadow survives the 5 mm opening) and 80 mm long, across the board edge.
        self.assertTrue(self.blob(100, 95, 107, 170).ready)

    def test_wide_at_the_edge_is_a_hand(self):
        view = self.blob(100, 150, 116, 170)          # 16 mm wide where it crosses the edge, only 320 mm2
        self.assertEqual((view.ready, view.reason), (False, "hand in view"))

    def test_narrow_at_the_edge_and_small_is_not_a_hand(self):
        self.assertTrue(self.blob(100, 140, 112, 170).ready)   # 12 mm wide at the edge, 360 mm2

    def test_a_big_wide_blob_inside_the_board_is_a_hand(self):
        view = self.blob(100, 100, 122, 122)          # 484 mm2, touches no edge
        self.assertEqual((view.ready, view.reason), (False, "hand in view"))

    def test_real_photo_is_ready(self):
        # The one real frame: 4/4 markers, two wires, the green block, no hand.
        frame = cv2.imread(str(ROOT / "test_photos" / "01_baseline.png"), cv2.IMREAD_COLOR)
        _, view = self.assess_still(frame)
        self.assertTrue(view.ready, view.reason)


# ---------------------------------------------------------------- mentor loop

class FakePerceive:
    """Plays back Looks (or exceptions); each call is one would-be paid SAM call."""

    def __init__(self, events, *results):
        self.events, self.results, self.calls = events, list(results), 0

    def __call__(self, frame):
        self.calls += 1
        self.events.append("SAM")
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, Exception):
            raise item
        return item


def look(**slots):
    """SAM and colour agree on these wires."""
    return Look(obs(**slots), obs(**slots))


def split(sam, colour):
    """SAM sees sam (dict), colour sees colour (dict): the witnesses disagree."""
    return Look(obs(**sam), obs(**colour))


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

    def press_n(self, m):
        m.key("n")
        self.run_frames(m)

    def said(self):
        return [e for e in self.events if e not in ("SAM", "TICK")]

    def test_start_says_step_one(self):
        self.make(look())
        self.assertEqual(self.events, ["Red wire into terminal 2."])

    def test_nothing_is_checked_without_n(self):
        m = self.make(look(T2="red wire"))
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 0)

    def test_check_waits_for_a_clear_view(self):
        m = self.make(look(T2="red wire"))
        m.key("n")
        self.run_frames(m, view=NOT_READY)
        self.assertEqual(self.perceive.calls, 0)
        m.frame("frame", READY)
        self.assertEqual(self.perceive.calls, 1)

    def test_n_is_refused_while_the_camera_is_zoomed_out_and_makes_no_sam_call(self):
        # LX-6: not queued to fire later either: the worker fixes the zoom, then presses n again.
        m = self.make(look(T2="red wire"))
        zoomed = View(False, "Camera zoomed out: fix zoom", zoomed_out=True, px_per_mm=2.9)
        m.key("n")
        self.run_frames(m, view=zoomed)
        self.assertEqual((self.perceive.calls, self.events.count("TICK")), (0, 0))
        self.assertEqual(self.said()[-1], "Camera zoomed out: fix zoom")
        self.assertEqual(self.said().count("Camera zoomed out: fix zoom"), 1)   # said once, not every frame
        self.run_frames(m)   # the zoom is fixed; no n pressed since
        self.assertEqual(self.perceive.calls, 0)
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.perceive.calls, 1)

    def test_a_tick_starts_every_sam_call_and_checking_is_said_once_on_n(self):
        # Builder, Oct 29: a short tick, played in parallel with the SAM call. PL-1 (Nov 2): n also says
        # "Checking." once, at the press, not per SAM call.
        m = self.make(split({"T2": "red wire"}, {}), look(T2="red wire"))
        m.key("n")
        self.run_frames(m)
        self.assertEqual(self.events.count("TICK"), self.events.count("SAM"))
        self.assertEqual(self.events.count("SAM"), 2)
        for i, e in enumerate(self.events):
            if e == "SAM":
                self.assertEqual(self.events[i - 1], "TICK")
        self.assertEqual(self.events.count("Checking."), 1)
        self.assertLess(self.events.index("Checking."), self.events.index("TICK"))

    def test_clean_step_passes_in_one_look_and_says_the_next_step(self):
        # Builder, Oct 29: one SAM look + the colour cross-check replaces pass_frames = 3.
        m = self.make(look(T2="red wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-2:], ["Step 1 done.", "Blue wire into terminal 3."])
        self.assertEqual(m.k, 1)

    def test_full_run_through_both_steps(self):
        m = self.make(look(T2="red wire"))
        self.press_n(m)
        self.perceive.results = [look(T2="red wire", T3="blue wire")]
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)
        self.assertEqual(self.said()[-2:], ["Step 2 done.", "All steps done."])
        self.assertTrue(m.done)
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)   # nothing left to check

    def test_ahead_of_plan_passes_every_step_already_done(self):
        # Red T2 and blue T3 at step 1: step 2's placement is right, not an extra blue wire to take out.
        m = self.make(look(T2="red wire", T3="blue wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-2:], ["Steps 1 and 2 done.", "All steps done."])
        self.assertTrue(m.done)

    def test_out_of_order_says_the_early_step_and_the_current_one(self):
        # Blue T3 with T2 empty at step 1: step 2 is done early; step 1 is still the one to do.
        m = self.make(look(T3="blue wire"))
        self.press_n(m)
        self.assertEqual(self.said()[-1], "Step 2 done early. Now red wire into terminal 2.")
        self.assertEqual(m.k, 0)
        self.perceive.results = [look(T2="red wire", T3="blue wire")]
        self.press_n(m)
        self.assertEqual(self.said()[-2:], ["Steps 1 and 2 done.", "All steps done."])

    def test_ahead_never_skips_a_step_only_the_worker_can_confirm(self):
        plan = Plan.from_dict({"steps": [
            {"id": 1, "instruction": "Red wire into terminal 2.", "verification": "visual",
             "place": [{"slot": "T2", "part": "red wire"}]},
            {"id": 2, "instruction": "Tighten the screw.", "verification": "human", "place": []},
            {"id": 3, "instruction": "Blue wire into terminal 3.", "verification": "visual",
             "place": [{"slot": "T3", "part": "blue wire"}]}]}, BOARD)
        self.events = []
        self.perceive = FakePerceive(self.events, look(T2="red wire", T3="blue wire"))
        m = Mentor(plan, perceive=self.perceive, speak=self.events.append, cue=lambda: None)
        m.start()
        self.press_n(m)
        self.assertEqual(self.said()[-2:], ["Step 1 done. Step 3 done early.", "Tighten the screw."])
        self.assertEqual(m.k, 1)

    HUMAN_PLAN = {"steps": [
        {"id": 1, "instruction": "Red wire into terminal 2.", "verification": "visual",
         "place": [{"slot": "T2", "part": "red wire"}]},
        {"id": 2, "instruction": "Blue wire into terminal 3.", "verification": "visual",
         "place": [{"slot": "T3", "part": "blue wire"}]},
        {"id": 3, "instruction": "Tighten both screws.", "verification": "human", "place": []},
        {"id": 4, "instruction": "Red wire into terminal 4.", "verification": "visual",
         "place": [{"slot": "T4", "part": "red wire"}]}]}

    def make_human(self, *results):
        self.events = []
        self.perceive = FakePerceive(self.events, *results)
        m = Mentor(Plan.from_dict(self.HUMAN_PLAN, BOARD), perceive=self.perceive, speak=self.events.append)
        m.start()
        return m

    def test_ahead_of_plan_stops_at_an_unconfirmed_human_step(self):
        # Everything is on the board at step 1: steps 1-2 pass, the jump stops at 3 (worker confirms).
        m = self.make_human(look(T2="red wire", T3="blue wire", T4="red wire"))
        self.press_n(m)
        self.assertEqual(self.said()[-2:], ["Steps 1 and 2 done.", "Tighten both screws."])
        self.assertEqual(m.k, 2)
        self.assertFalse(m.done)

    def test_n_on_a_human_step_never_checks_or_advances(self):
        m = self.make_human(look(T2="red wire", T3="blue wire", T4="red wire"))
        self.press_n(m)
        calls = self.perceive.calls
        self.press_n(m)
        self.assertEqual(self.perceive.calls, calls)
        self.assertEqual(m.k, 2)
        self.assertEqual(self.said()[-1], "Press c when you have done it.")

    def test_c_on_a_human_step_advances_exactly_one(self):
        m = self.make_human(look(T2="red wire", T3="blue wire", T4="red wire"))
        self.press_n(m)
        m.key("c")
        self.run_frames(m)
        self.assertEqual(m.k, 3)                    # step 4 is on the board, but c is not a camera check
        self.assertFalse(m.done)
        self.assertEqual(self.said()[-2:], ["Step 3 confirmed.", "Red wire into terminal 4."])
        m.key("c")                                  # step 4 is a camera step: c does nothing to it
        self.assertEqual(m.k, 3)

    def test_c_on_a_camera_step_says_the_camera_checks_it(self):
        m = self.make_human(look(T2="red wire"))
        m.key("c")
        self.assertEqual(m.k, 0)
        self.assertEqual(self.said()[-1], "This step is checked by the camera.")
        self.assertEqual(self.perceive.calls, 0)

    def test_c_on_the_last_human_step_finishes(self):
        plan = Plan.from_dict({"steps": [{"id": 1, "instruction": "Tighten.", "verification": "human", "place": []}]},
                              BOARD)
        self.events = []
        m = Mentor(plan, perceive=FakePerceive(self.events), speak=self.events.append)
        m.start()
        m.key("c")
        self.assertTrue(m.done)
        self.assertEqual(self.said()[-2:], ["Step 1 confirmed.", "All steps done."])

    def test_the_last_words_said_are_the_on_screen_message(self):
        m = self.make(look(T3="blue wire"))
        self.press_n(m)
        self.assertEqual(m.message, "Step 2 done early. Now red wire into terminal 2.")

    def test_wrong_wire_seen_by_both_fails_in_one_look(self):
        m = self.make(look(T2="blue wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "Terminal 2 needs the red wire.")
        self.assertEqual(m.k, 0)

    def test_disagreement_looks_again_once_per_press(self):
        m = self.make(split({"T2": "red wire"}, {"T2": "blue wire"}), split({"T2": "red wire"}, {}),
                      split({"T2": "red wire"}, {}), look(T2="red wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)   # look, disagree, look again, disagree: stop
        self.assertEqual(self.said()[-1], "Not sure about terminal 2. Check it.")
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 4)   # disagree, then agree
        self.assertEqual(self.said()[-2:], ["Step 1 done.", "Blue wire into terminal 3."])

    def test_unsure_never_passes_in_the_mentor(self):
        low = Look(Observation({"T2": Seen("red wire", 90.0)}, set(), {"T2": 0.2}), obs(T2="red wire"))
        m = self.make(low)
        self.press_n(m)
        self.assertEqual(m.last.state, "UNSURE")
        self.assertEqual(m.k, 0)
        self.assertFalse(m.done)
        self.assertEqual(self.said()[-1], "Not sure about terminal 2. Check it.")
        self.assertEqual(self.perceive.calls, 1)   # a low score is not rechecked on the same still view
        m.key("r")
        self.assertEqual(self.said()[-1], "Not sure about terminal 2. Check it.")

    def test_empty_slot_says_what_is_missing_without_rechecking(self):
        m = self.make(look())
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "Terminal 2 is empty: add red wire.")

    def test_r_repeats_the_instruction_without_a_check(self):
        # '?' is a typed question now (ANSWER mode); 'r' repeats.
        m = self.make(look())
        m.key("r")
        m.key("?")
        self.run_frames(m)
        self.assertEqual(self.said(), ["Red wire into terminal 2.", "Red wire into terminal 2."])
        self.assertEqual(self.perceive.calls, 0)

    def test_ask_gives_the_answerer_the_last_look_verdict_expected_step_and_crop(self):
        got = []

        def answerer(question, context, crop=None):
            got.append((question, context, crop))
            return "Terminal 3 has the blue wire."

        self.events = []
        crop = np.zeros((4, 4, 3), np.uint8)
        self.perceive = FakePerceive(self.events, Look(obs(T2="red wire", T3="blue wire"),
                                                       obs(T2="red wire", T3="blue wire"), crop))
        m = Mentor(PLAN, perceive=self.perceive, speak=self.events.append, answer=answerer)
        m.start()
        self.press_n(m)                                   # step 1: blue in T3 is early -> FAIL
        state, k = m.last.state, m.k
        self.assertEqual(m.ask("why isn't this step done?"), "Terminal 3 has the blue wire.")
        question, context, given_crop = got[0]
        self.assertEqual(question, "why isn't this step done?")
        self.assertEqual(context["step"]["id"], 1)
        self.assertEqual(context["expected"], {"T2": "red wire"})
        self.assertEqual(context["observed"]["camera"], {"T2": "red wire", "T3": "blue wire"})
        self.assertEqual(context["verdict"]["state"], "FAIL")
        self.assertIs(given_crop, crop)
        self.assertEqual(self.said()[-1], "Terminal 3 has the blue wire.")
        self.assertEqual((m.last.state, m.k, self.perceive.calls), (state, k, 1))   # explaining changes nothing

    def test_a_contradicting_spark_cannot_change_the_status_line(self):
        # Spark says the step passed and claims a planned-but-unseen wire; the verdict says FAIL.
        self.events = []
        self.perceive = FakePerceive(self.events, look(T2="blue wire"))
        m = Mentor(PLAN, perceive=self.perceive, speak=self.events.append,
                   answer=lambda q, c, crop=None: answer(q, c, ask=lambda msgs, image=None: SimpleNamespace(
                       text="Step 1 is done. Terminal 2 has the red wire.")))
        m.start()
        self.press_n(m)
        status, verdict, said = m.status, m.last, self.said()[-1]
        self.assertTrue(status.startswith("step 1: FAIL"))
        self.assertEqual(m.ask("is it done?"), "not sure")
        self.assertEqual((m.status, m.last, m.k), (status, verdict, 0))
        m.key("r")                                         # the spoken status is the template, not Spark
        self.assertEqual(self.said()[-1], said)
        self.assertEqual(said, say_instruction(PLAN.steps[0], verdict))

    def test_every_result_carries_step_frame_and_time(self):
        clock = Clock()
        clock.t = 12.5
        self.events = []
        self.perceive = FakePerceive(self.events, look(T2="red wire"))
        m = Mentor(PLAN, perceive=self.perceive, speak=self.events.append, clock=clock)
        m.start()
        frame = np.full((4, 4, 3), 7, np.uint8)
        m.key("n")
        m.frame(frame, READY)
        self.assertEqual(m.last_look.step_id, 1)
        self.assertEqual(m.last_look.frame_id, hashlib.sha256(frame.tobytes()).hexdigest()[:12])
        self.assertEqual(m.last_look.t_monotonic, 12.5)

    def test_a_result_for_another_step_is_ignored_as_stale(self):
        m = self.make(look())
        stale = replace(look(T2="red wire"), step_id=2, frame_id="abc123abc123", t_monotonic=1.0)
        with self.assertLogs("assemvio.mentor", "INFO") as logs:
            self.assertIsNone(m.apply(stale))
        self.assertTrue(any("stale result ignored" in line for line in logs.output))
        self.assertEqual((m.k, m.last, m.last_look), (0, None, None))
        self.assertEqual(self.said(), ["Red wire into terminal 2."])
        fresh = replace(look(T2="red wire"), step_id=1, frame_id="abc123abc123", t_monotonic=2.0)
        self.assertEqual(m.apply(fresh).state, "PASS")
        self.assertEqual(m.k, 1)

    def test_an_unstamped_result_is_stale_too(self):
        m = self.make(look())
        with self.assertLogs("assemvio.mentor", "INFO"):
            self.assertIsNone(m.apply(look(T2="red wire")))
        self.assertEqual(m.k, 0)

    def test_ask_before_any_look(self):
        got = []
        self.events = []
        m = Mentor(PLAN, perceive=FakePerceive(self.events, look()), speak=self.events.append,
                   answer=lambda q, c, crop=None: got.append((c, crop)) or "not sure")
        m.start()
        self.assertEqual(m.ask("what is this?"), "not sure")
        self.assertIsNone(got[0][0]["observed"])
        self.assertIsNone(got[0][1])

    def test_out_of_budget_is_said_not_raised(self):
        m = self.make(BudgetExceeded("SAM 3.1 refused: 20 of 20 calls already used today"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "I can't check: today's API calls are used up.")

    def test_block_ends_not_sure_is_said_not_guessed(self):
        m = self.make(BlockUnsure("block ends not sure (body measured 53.0 mm vs 43.0, latch 0.0 mm vs 5.0)"))
        self.press_n(m)
        self.assertEqual(self.said()[-1], "Not sure where the holes are.")
        self.assertEqual(m.k, 0)

    def test_a_failed_check_is_said_not_raised(self):
        m = self.make(RuntimeError("paper normalization skipped this photo"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(self.said()[-1], "I couldn't check that. Press n to try again.")


if __name__ == "__main__":
    unittest.main()
