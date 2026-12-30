"""Zoom gate (zoom-gate branch): the gate reads the apparent marker px/mm, with real headroom.

frames/ showed two clusters (docs/PERF.md): zoomed out ~1.95 px/mm, correctly zoomed ~4.90. The old gate used
the edge-width-corrected value, which sits at ~3.3 when the zoom is right, against a bar of 3.3: no headroom.
No camera, no API: the frames are synthetic, plus the saved ones when frames/ is present (it is gitignored).
"""
import os
import unittest
from pathlib import Path
from unittest import mock

import cv2

from assemvio import mentor as mentor_mod
from assemvio.mentor import Mentor, ViewGate
from assemvio.vision.mentor_view import render
from assemvio.zoomfix import GIVE_UP, ZoomRecovery
from tests.test_mentor import BOARD, PLAN, Clock, FakePerceive, look, page_frame

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "frames"


def gate_view(frame):
    clock = Clock()
    gate = ViewGate(BOARD, clock=clock)
    gate.assess(frame)
    clock.t = 1.1
    return gate.assess(frame)


class GateOnApparentScaleTests(unittest.TestCase):
    def test_the_bar_sits_between_the_two_clusters(self):
        self.assertTrue(1.95 < mentor_mod.MIN_PX_PER_MM < 4.90)
        self.assertAlmostEqual(mentor_mod.MIN_PX_PER_MM, (1.95 + 4.90) / 2, delta=0.05)

    def test_the_gate_takes_no_edge_width_baseline(self):
        with self.assertRaises(TypeError):
            ViewGate(BOARD, baseline_w=1.0)

    def test_a_correctly_zoomed_frame_is_clear_with_headroom(self):
        # ~4.7 px/mm apparent: the old corrected value for such a frame was ~3.1 and could trip
        view = gate_view(cv2.resize(page_frame(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
        self.assertTrue(view.ready, view.reason)
        self.assertGreater(view.px_per_mm, 4.0)

    def test_a_zoomed_out_frame_is_refused(self):
        view = gate_view(cv2.resize(page_frame(), None, fx=0.17, fy=0.17, interpolation=cv2.INTER_AREA))   # ~2 px/mm
        self.assertFalse(view.ready)
        self.assertTrue(view.zoomed_out)

    def test_the_env_override_moves_the_bar(self):
        frame = cv2.resize(page_frame(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)   # ~4.7
        with mock.patch.dict(os.environ, {"ASSEMVIO_MIN_PX_PER_MM": "6"}):
            self.assertTrue(gate_view(frame).zoomed_out)
        with mock.patch.dict(os.environ, {"ASSEMVIO_MIN_PX_PER_MM": "1"}):
            self.assertFalse(gate_view(frame).zoomed_out)

    def test_a_bad_env_value_is_ignored(self):
        with mock.patch.dict(os.environ, {"ASSEMVIO_MIN_PX_PER_MM": "lots"}):
            self.assertEqual(ViewGate(BOARD).min_px_per_mm, mentor_mod.MIN_PX_PER_MM)

    def test_the_status_bar_shows_the_zoom(self):
        frame = cv2.resize(page_frame(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        view = gate_view(frame)
        m = Mentor(PLAN, perceive=FakePerceive([], look()), speak=lambda t: None, cue=lambda: None)
        m.start()
        with mock.patch.object(cv2, "putText") as put:
            render(frame, view, m, lambda: "shape check today 0/0")
        shown = [c.args[1] for c in put.call_args_list]
        self.assertIn(f"zoom {view.px_per_mm:.1f} px/mm", " | ".join(shown))


@unittest.skipUnless(FRAMES.is_dir(), "frames/ is gitignored; the saved frames are not in this checkout")
class SavedFramesTests(unittest.TestCase):
    def frames(self, *prefixes):
        return [p for pre in prefixes for p in sorted(FRAMES.glob(f"{pre}*.png"))]

    def test_zoomed_out_frames_are_refused_with_no_shape_call(self):
        paths = self.frames("mentor_20261030-1201", "mentor_20261030-1202")
        self.assertTrue(paths)
        for path in paths:
            events = []
            perceive = FakePerceive(events, look(T2="red wire"))
            m = Mentor(PLAN, perceive=perceive, speak=events.append, cue=lambda: events.append("TICK"))
            m.start()
            frame = cv2.imread(str(path))
            view = gate_view(frame)
            self.assertTrue(view.zoomed_out, f"{path.name}: {view.px_per_mm}")
            m.key("n")
            m.frame(frame, view)
            self.assertEqual(perceive.calls, 0, path.name)

    def test_correctly_zoomed_frames_clear_the_zoom_gate(self):
        paths = self.frames("mentor_20261030-1218", "learn_20261030-1218", "learn_20261030-1214", "mentor_20261030-1205")
        self.assertTrue(paths)
        for path in paths:
            self.assertFalse(gate_view(cv2.imread(str(path))).zoomed_out, path.name)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.t, self.applied, self.said = 0.0, [], []
        self.rec = ZoomRecovery(lambda: self.applied.append(self.t), self.said.append, clock=lambda: self.t)

    def tick(self, to, out):
        self.t = to
        self.rec.update(out)

    def test_it_does_nothing_while_the_zoom_is_right(self):
        for t in range(0, 30, 1):
            self.tick(t, False)
        self.assertEqual((self.applied, self.said), ([], []))

    def test_it_reapplies_the_zoom_at_once_then_at_most_every_5_s(self):
        for t in (0, 1, 2, 4.9, 5, 7, 9.9):
            self.tick(t, True)
        self.assertEqual(self.applied, [0, 5])

    def test_after_3_failed_reapplies_it_stops_and_says_check_auto_framing(self):
        for t in range(0, 40):
            self.tick(t, True)
        self.assertEqual(len(self.applied), 3)
        self.assertEqual(self.applied, [0, 5, 10])
        self.assertTrue(self.said and all(s == GIVE_UP for s in self.said))
        self.assertEqual(GIVE_UP, "Camera zoomed out: check Logi auto-framing")

    def test_the_message_is_spoken_at_most_once_per_10_s(self):
        for t in range(0, 61):
            self.tick(t, True)
        self.assertEqual(len(self.said), 5)   # first at 15 s, then 25, 35, 45, 55

    def test_a_good_frame_resets_the_count(self):
        for t in (0, 5, 10):
            self.tick(t, True)
        self.tick(11, False)
        self.tick(12, True)
        self.assertEqual(self.applied, [0, 5, 10, 12])
        self.assertEqual(self.said, [])


if __name__ == "__main__":
    unittest.main()
