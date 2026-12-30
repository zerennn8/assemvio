"""Checking with one corner marker covered: only where the connector's config allows it, and leaning to "not sure"."""
import contextlib
import io
import unittest
from unittest import mock

import cv2
import numpy as np

from assemvio import hardware, shape
from assemvio.camera import RigError
from assemvio.mentor import View, ViewGate
from assemvio.shape import find_wires
from assemvio.vision import photo
from tests import test_shape as drawn
from tests.test_mentor import BOARD, Clock, board_px, page_frame


def covered(frame, *ids):
    """The frame with these markers painted over in paper white."""
    out, r = frame.copy(), BOARD.marker_size_mm / 2 + 1
    for i in ids:
        x, y = BOARD.markers[i]
        cv2.rectangle(out, board_px(frame, x - r, y - r), board_px(frame, x + r, y + r), (255, 255, 255), -1)
    return out


def view_of(frame, min_markers):
    clock = Clock()
    gate = ViewGate(BOARD, still_s=1.0, clock=clock, min_px_per_mm=0, min_markers=min_markers)
    gate.assess(frame)
    clock.t += 2
    return gate.assess(frame)


class ConfigTests(unittest.TestCase):
    def test_the_old_block_still_needs_every_marker(self):
        self.assertIsNone(hardware.load_min_markers(hardware.CONFIG / "terminal_block.json"))

    def test_the_taped_row_allows_three(self):
        self.assertEqual(hardware.load_min_markers(hardware.CONFIG / "terminal_block_6.json"), 3)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.frame = page_frame(block_at=(60, 80))

    def test_three_are_enough_only_when_allowed(self):
        one_gone = covered(self.frame, 3)
        self.assertEqual(view_of(one_gone, None).reason, "markers 3/4 visible")
        view = view_of(one_gone, 3)
        self.assertTrue(view.ready, view.reason)
        self.assertFalse(view.all_markers)

    def test_two_are_never_enough(self):
        self.assertEqual(view_of(covered(self.frame, 2, 3), 3).reason, "markers 2/4 visible")

    def test_all_four_says_so(self):
        self.assertTrue(view_of(self.frame, 3).all_markers)


class BandTests(unittest.TestCase):
    """The band round the line between two holes where a strip is too close to call."""

    def score_at(self, pitches, **kw):
        img, block = drawn.paper(), drawn.BLOCK
        x, y = drawn.POSE.p0 + (block.hole1_mm + pitches * block.pitch_mm) * drawn.POSE.u
        drawn.line(img, [(x, y), (x, y + 8)], drawn.BLACK, 2.3)
        drawn.line(img, [(x, y + 8), (x, y + 30)], drawn.RED, 1.3)
        (row,) = find_wires(img, drawn.POSE, block, drawn.PX, **kw)
        return row["score"]

    def test_three_markers_widen_it(self):
        self.assertGreaterEqual(self.score_at(3.36), hardware.SHAPE_MIN_SCORE)
        self.assertLess(self.score_at(3.36, boundary=shape.BOUNDARY_3), hardware.SHAPE_MIN_SCORE)

    def test_a_wire_in_the_middle_of_its_hole_is_still_read(self):
        self.assertGreaterEqual(self.score_at(3.0, boundary=shape.BOUNDARY_3), hardware.SHAPE_MIN_SCORE)

    def test_perceive_uses_the_wide_band_only_with_a_marker_missing(self):
        frame = page_frame(block_at=(60, 80))
        for ids, band in (((), shape.BOUNDARY), ((3,), shape.BOUNDARY_3)):
            with self.subTest(covered=ids), mock.patch.object(photo, "find_wires", return_value=[]) as find, \
                    contextlib.redirect_stdout(io.StringIO()):
                photo.perceive(covered(frame, *ids), BOARD, min_markers=3)
                self.assertEqual(find.call_args.args[5], band)

    def test_perceive_without_permission_still_refuses(self):
        with self.assertRaises(RigError):
            photo.perceive(covered(page_frame(block_at=(60, 80)), 3), BOARD)


class LearnTests(unittest.TestCase):
    """Learning asks the expert only for a colour, never which hole, so a slipped wire would be saved in the wrong one."""

    def test_learning_wants_every_marker(self):
        from assemvio.learn import Learner
        said, looked = [], []
        learner = Learner(BOARD, look=looked.append, speak=said.append)
        self.assertFalse(learner.start(np.zeros((4, 4, 3), np.uint8), View(True, "clear", all_markers=False)))
        self.assertEqual((said, looked), (["Uncover all the corner markers. Press L again."], []))


if __name__ == "__main__":
    unittest.main()
