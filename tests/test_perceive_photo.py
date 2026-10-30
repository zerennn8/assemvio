"""perceive_photo: warp + normalize (existing code) -> segment -> zone by overlap, color with the ends cut off."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.block import Block, BlockPose
from assemvio.board import Board
from assemvio.observe import Detection
from scripts import perceive_photo
from assemvio.vision import photo
from assemvio.vision import rig
from scripts.perceive_photo import main
from assemvio.vision.photo import wire_color, wire_terminal
from assemvio.vision.paper_board import board_dict
from tests.test_check_rig import board_px, warped_page
from tests.test_perceive import capture

PX = perceive_photo.SEG_PX_PER_MM
BLOCK = Block.load()
RED, BLUE, SHROUD = (30, 30, 220), (220, 40, 30), (20, 20, 20)


def straight_wire(length_mm=20, end_mm=6, body=RED, ends=SHROUD, px=PX):
    """A horizontal wire on grey paper: `ends` color for end_mm at each end, `body` between. (img, mask)."""
    img = np.full((40 * px, 40 * px, 3), 190, np.uint8)
    y0, y1, x0 = 10 * px, 12 * px, 5 * px
    x1 = x0 + length_mm * px
    img[y0:y1, x0:x1] = ends
    img[y0:y1, x0 + end_mm * px:x1 - end_mm * px] = body
    mask = np.zeros(img.shape[:2], bool)
    mask[y0:y1, x0:x1] = True
    return img, mask


class WireColorTest(unittest.TestCase):
    def test_six_mm_ends_are_left_out_of_the_median(self):
        img, mask = straight_wire()               # 12 mm of black shroud, 8 mm of red: shrouds win the median
        self.assertEqual(wire_color(img, mask, PX)[0], "red")
        self.assertEqual(wire_color(img, mask, PX, end_mm=0)[0], "black")

    def test_blue_and_black_wires(self):
        self.assertEqual(wire_color(*straight_wire(body=BLUE), PX)[0], "blue")
        self.assertEqual(wire_color(*straight_wire(body=SHROUD), PX)[0], "black")

    def test_a_wire_shorter_than_both_ends_has_no_color(self):
        img, mask = straight_wire(length_mm=10, end_mm=4)
        self.assertEqual(wire_color(img, mask, PX), (None, None))

    def test_color_reuses_observe_thresholds(self):
        from assemvio import observe
        self.assertIs(photo.classify_color, observe.classify_color)


def wire_mm(points, width_mm=1.5):
    """A wire mask in warped-panel px through board-mm points (a polyline)."""
    m = np.zeros((170 * PX, 170 * PX), np.uint8)
    pts = np.round(np.array(points, float) * PX).astype(np.int32)
    cv2.polylines(m, [pts], False, 1, max(1, round(width_mm * PX)))
    return m > 0


# The body's hole-1 front corner, placed so hole 3 is at x = 77.5 and hole 4 at ~82.6 whatever hole1_mm is.
P0X = 77.5 - BLOCK.hole1_mm - 2 * BLOCK.pitch_mm


def pose_at(p0=(P0X, 92.0), angle_deg=0.0):
    """A block pose: hole 1 end at p0 (front corner), axis at angle_deg, front edge through p0."""
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return BlockPose(np.array(p0, float), u, np.array([-u[1], u[0]]), 53.0, 18.0, angle_deg, None)


class TerminalTest(unittest.TestCase):
    # Block square to the paper with its hole-1 front corner at (59, 92): front edge y = 92, wires come from
    # below. Holes at x = 59 + hole1_mm + 5.08 (i - 1) (hole1_mm from config/terminal_block.json).
    def setUp(self):
        self.pose = pose_at()

    def terminal(self, points, width_mm=1.5, pose=None):
        return wire_terminal(wire_mm(points, width_mm), pose or self.pose, BLOCK, PX)

    def test_threshold_is_15_mm(self):
        # Builder, Oct 29: wire ends were seen up to 9.1 mm in front of the block; 12 left too little margin.
        self.assertEqual(photo.REACH_MM, 15.0)

    def test_the_end_nearest_the_block_picks_the_hole(self):
        t = self.terminal([(77.5, 99), (77.5, 140), (40, 165)])
        self.assertEqual(t["terminal"], "T3")
        self.assertAlmostEqual(t["end_mm"][0], 77.5, delta=0.3)
        self.assertAlmostEqual(t["dist_mm"], 7.0, delta=0.6)    # the mask ends 7 mm in front of y = 92

    def test_which_end_is_drawn_first_does_not_matter(self):
        self.assertEqual(self.terminal([(40, 165), (77.5, 140), (77.5, 99)])["terminal"], "T3")

    def test_an_end_beyond_15_mm_is_none(self):
        t = self.terminal([(77.5, 109), (77.5, 150)])
        self.assertIsNone(t["terminal"])
        self.assertGreater(t["dist_mm"], 15)
        self.assertAlmostEqual(t["end_mm"][0], 77.5, delta=0.3)      # the end is still reported for the debug image

    def test_an_end_behind_the_front_edge_is_distance_0(self):
        t = self.terminal([(82.5, 89), (82.5, 140)])
        self.assertEqual((t["terminal"], t["dist_mm"]), ("T4", 0.0))

    def test_past_the_end_of_the_block_is_none(self):
        self.assertIsNone(self.terminal([(50, 95), (50, 140)])["terminal"])

    def test_hole_boundaries_come_from_the_block_not_the_paper(self):
        edge = P0X + BLOCK.hole1_mm + BLOCK.pitch_mm / 2      # T1/T2 boundary, from the config
        self.assertEqual(self.terminal([(edge + 0.3, 95), (edge + 0.3, 140)], 0.3)["terminal"], "T2")
        self.assertEqual(self.terminal([(edge - 0.3, 95), (edge - 0.3, 140)], 0.3)["terminal"], "T1")

    def test_a_turned_block_moves_its_holes(self):
        # The Oct 28 false FAIL: the block turned and slid; a wire into hole 2 must stay T2.
        pose = pose_at((61.5, 93.4), -8.9)
        end = pose.hole_center(2, BLOCK) + pose.n * 7
        far = end + pose.n * 40
        self.assertEqual(self.terminal([tuple(end), tuple(far)], pose=pose)["terminal"], "T2")


WIRE_END_Y, WIRE_FAR_Y = 99, 150   # like 01_baseline: the wire mask stops where the shroud starts, 7 mm out


GREEN = (40, 170, 40)
# As the camera sees the block: the full-depth body (front edge y = 92, holes as in TerminalTest) and the narrow
# latch tab past its far end.
BODY_MM = [(P0X, 74), (P0X + BLOCK.body_length_mm, 74), (P0X + BLOCK.body_length_mm, 92), (P0X, 92)]
LATCH_MM = [(P0X + BLOCK.body_length_mm, 80), (P0X + BLOCK.body_length_mm + BLOCK.latch_mm, 80),
            (P0X + BLOCK.body_length_mm + BLOCK.latch_mm, 84), (P0X + BLOCK.body_length_mm, 84)]


def photo_with_wires(wires, block=True):
    """The synthetic camera view of the printed board, with the green block and wires painted on:
    [(x_mm, color)]. A black shroud from y 91 to y 99, then the colored wire to y 150."""
    img = cv2.cvtColor(warped_page(), cv2.COLOR_GRAY2BGR)
    if block:
        for poly in (BODY_MM, LATCH_MM):
            cv2.fillPoly(img, [np.round([board_px(x, y) for x, y in poly]).astype(np.int32)], GREEN)
    for x, color in wires:
        for (y0, y1), c in (((91, WIRE_END_Y), SHROUD), ((WIRE_END_Y, WIRE_FAR_Y), color)):
            p0, p1 = board_px(x, y0), board_px(x, y1)
            cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), c, 7)
    return img


def fake_segment(wires):
    """Stands in for perceive.segment: one 'wire' mask per painted wire (insulation only, as SAM returned it)."""
    def segment(image, prompts):
        assert image.shape[:2] == (170 * PX, 170 * PX), image.shape
        out = []
        if "wire" in prompts:
            for x, _ in wires:
                out.append(Detection("wire", wire_mm([(x, WIRE_END_Y), (x, WIRE_FAR_Y)], 2.0), 0.9))
        return out
    return segment


class MainTest(unittest.TestCase):
    WIRES = [(77.5, RED), (82.5, BLUE)]    # into T3 and T4

    def run_main(self, truth, wires=WIRES, block=True):
        orig = photo.segment
        photo.segment = fake_segment(wires)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                cv2.imwrite(str(d / "01_baseline.png"), photo_with_wires(wires, block))
                (d / "truth.json").write_text(json.dumps({"01_baseline.png": truth}))
                code, out = capture(main, ["perceive_photo.py", str(d / "01_baseline.png"), "--truth",
                                           str(d / "truth.json"), "--out", str(d / "overlay.png"),
                                           "--debug-out", str(d / "ends.png")])
                overlay = cv2.imread(str(d / "overlay.png"))
                self.debug = cv2.imread(str(d / "ends.png"))
        finally:
            photo.segment = orig
        return code, out, overlay

    def test_prints_each_zone_against_truth_and_passes(self):
        code, out, overlay = self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"T3 = red wire\s.*PASS")
        self.assertRegex(out, r"T4 = blue wire\s.*PASS")
        for z in ("T1", "T2", "T5", "T6"):
            self.assertRegex(out, rf"{z} = empty\s.*PASS")
        self.assertRegex(out, r"end \(77\.\d, 99\.\d\) mm, [67]\.\d mm from the front edge")
        self.assertEqual(overlay.shape[:2], (170 * PX, 170 * PX))

    def test_debug_image_marks_the_chosen_ends(self):
        self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertEqual(self.debug.shape[:2], (170 * PX, 170 * PX))
        dot = photo.END_DOT
        x, y = round(77.5 * PX), round(99.5 * PX)
        self.assertTrue(np.all(self.debug[y - 2:y + 3, x - 2:x + 3] == dot, axis=-1).any())

    def test_a_wrong_color_fails_its_zone_and_the_exit_code(self):
        code, out, _ = self.run_main({"T3": "blue wire", "T4": "blue wire"})
        self.assertEqual(code, 1)
        self.assertRegex(out, r"T3 = red wire\s.*truth blue wire.*FAIL")

    def test_wires_where_truth_says_empty_fail(self):
        code, out, _ = self.run_main({})          # {} is a real entry: every zone empty
        self.assertEqual(code, 1)
        self.assertRegex(out, r"T3 = red wire\s.*truth empty.*FAIL")

    def test_block_ends_not_sure_is_an_error_not_a_guess(self):
        global BODY_MM, LATCH_MM
        saved = BODY_MM, LATCH_MM
        BODY_MM = [(P0X, 74), (P0X + 53, 74), (P0X + 53, 92), (P0X, 92)]     # 10 mm too long, no latch
        LATCH_MM = BODY_MM
        try:
            code, out, _ = self.run_main({"T3": "red wire", "T4": "blue wire"})
        finally:
            BODY_MM, LATCH_MM = saved
        self.assertEqual(code, 2)
        self.assertIn("ends not sure", out)
        self.assertNotIn("terminal T", out)          # no wire was assigned to a hole

    def test_no_block_is_an_error_not_a_guess(self):
        code, out, _ = self.run_main({"T3": "red wire", "T4": "blue wire"}, block=False)
        self.assertEqual(code, 2)
        self.assertIn("terminal block not found", out)

    def test_prints_the_block_pose(self):
        _, out, _ = self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertRegex(out, r"block p0 \(6\d\.\d, 9\d\.\d\) mm, angle -?\d\.\d deg, body 43\.0 mm, anchored on both ends")

    def test_a_photo_missing_from_truth_is_an_error(self):
        orig = photo.segment
        photo.segment = fake_segment(self.WIRES)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                cv2.imwrite(str(d / "other.png"), photo_with_wires(self.WIRES))
                (d / "truth.json").write_text("{}")
                code, out = capture(main, ["perceive_photo.py", str(d / "other.png"), "--truth",
                                           str(d / "truth.json"), "--out", str(d / "o.png")])
        finally:
            photo.segment = orig
        self.assertEqual(code, 2)
        self.assertIn("not in", out)

    def test_default_overlay_and_debug_images_go_to_the_debug_dir(self):
        orig = photo.segment, perceive_photo.DEBUG_DIR
        photo.segment = fake_segment(self.WIRES)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                perceive_photo.DEBUG_DIR = d / "debug"
                cv2.imwrite(str(d / "01_baseline.png"), photo_with_wires(self.WIRES))
                (d / "truth.json").write_text(json.dumps({"01_baseline.png": {"T3": "red wire", "T4": "blue wire"}}))
                capture(main, ["perceive_photo.py", str(d / "01_baseline.png"), "--truth", str(d / "truth.json")])
                written = sorted(f.name for f in (d / "debug").iterdir())
        finally:
            photo.segment, perceive_photo.DEBUG_DIR = orig
        self.assertEqual(written, ["01_baseline_ends.png", "01_baseline_sam.png"])
        self.assertEqual(rig.DEBUG_DIR, rig.ROOT / "debug")

    def test_answer_crop_is_the_block_and_its_reach_with_hole_labels(self):
        norm = np.full((170 * PX, 170 * PX, 3), 190, np.uint8)
        pose = pose_at()                                   # block 53 x 18 mm, front edge y = 92 from x 59
        crop = photo.answer_crop(norm, pose, BLOCK, PX)
        # block (18 mm deep, behind the edge) + 15 mm reach + 10 mm margin each side; 53 mm + 2 x 10 mm wide
        self.assertAlmostEqual(crop.shape[1] / PX, 53 + 20, delta=1)
        self.assertAlmostEqual(crop.shape[0] / PX, 18 + 15 + 20, delta=1)
        self.assertTrue((crop != 190).any())               # the labels and lanes are drawn on it

    def test_uses_the_existing_warp_and_normalization(self):
        from assemvio import normalize
        self.assertIs(photo.warp_board, normalize.warp_board)
        self.assertIs(photo.normalize_paper, normalize.normalize_paper)
        self.assertIs(photo._fit, rig._fit)


if __name__ == "__main__":
    unittest.main()


class ConceptLabelTest(unittest.TestCase):
    """LX-1: a mask keeps the colour of the SAM query that produced it; its own pixels never turn it bare."""

    def look(self, label, wire_colour=RED):
        orig = photo.segment
        photo.segment = lambda image, prompts: [Detection(label, wire_mm([(77.5, WIRE_END_Y), (77.5, WIRE_FAR_Y)], 2.0), 0.9)]
        try:
            obs, rows, *_ = photo.perceive(photo_with_wires([(77.5, wire_colour)]), Board.from_dict(board_dict()),
                                           ("yellow wire",), block=BLOCK)
        finally:
            photo.segment = orig
        return obs, rows

    def test_a_coloured_query_label_stays_even_when_the_pixels_name_no_colour(self):
        obs, _ = self.look("yellow wire", wire_colour=(90, 90, 90))   # grey insulation: the HSV median names no colour
        self.assertEqual(obs.occupied["T3"].part, "yellow wire")

    def test_the_label_is_kept_even_when_the_pixels_say_another_colour(self):
        obs, _ = self.look("yellow wire", wire_colour=RED)   # the cross-check, not this code, settles a split
        self.assertEqual(obs.occupied["T3"].part, "yellow wire")

    def test_a_bare_wire_query_still_takes_the_pixel_colour(self):
        obs, _ = self.look("wire", wire_colour=RED)
        self.assertEqual(obs.occupied["T3"].part, "red wire")
