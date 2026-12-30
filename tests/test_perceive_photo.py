"""perceive_photo: a synthetic camera photo -> warp + normalize -> block -> shape check, scored against truth."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.block import Block, BlockPose
from assemvio.board import Board
from scripts import perceive_photo
from assemvio.vision import photo
from assemvio.vision import rig
from scripts.perceive_photo import main
from assemvio.vision.paper_board import board_dict
from tests.test_check_rig import board_px, warped_page

PX = perceive_photo.SEG_PX_PER_MM
BLOCK = Block.load()
RED, BLUE, SHROUD = (30, 30, 220), (220, 40, 30), (20, 20, 20)


# The body's hole-1 front corner, placed so hole 3 is at x = 77.5 and hole 4 at ~82.6 whatever hole1_mm is.
P0X = 77.5 - BLOCK.hole1_mm - 2 * BLOCK.pitch_mm


def pose_at(p0=(P0X, 92.0), angle_deg=0.0):
    """A block pose: hole 1 end at p0 (front corner), axis at angle_deg, front edge through p0."""
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return BlockPose(np.array(p0, float), u, np.array([-u[1], u[0]]), 53.0, 18.0, angle_deg, None)


WIRE_END_Y, WIRE_FAR_Y = 99, 150   # as 01_baseline: insulation starts where the shroud ends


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


def capture(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue()


class MainTest(unittest.TestCase):
    WIRES = [(77.5, RED), (82.5, BLUE)]    # into T3 and T4

    def run_main(self, truth, wires=WIRES, block=True):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cv2.imwrite(str(d / "01_baseline.png"), photo_with_wires(wires, block))
            (d / "truth.json").write_text(json.dumps({"01_baseline.png": truth}))
            code, out = capture(main, ["perceive_photo.py", str(d / "01_baseline.png"), "--truth",
                                       str(d / "truth.json"), "--out", str(d / "overlay.png"),
                                       "--debug-out", str(d / "ends.png")])
            overlay = cv2.imread(str(d / "overlay.png"))
            self.debug = cv2.imread(str(d / "ends.png"))
        return code, out, overlay

    def test_prints_each_zone_against_truth_and_passes(self):
        code, out, overlay = self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"T3 = red wire\s.*PASS")
        self.assertRegex(out, r"T4 = blue wire\s.*PASS")
        for z in ("T1", "T2", "T5", "T6"):
            self.assertRegex(out, rf"{z} = empty\s.*PASS")
        self.assertRegex(out, r"end \(77\.\d, 9[34]\.\d\) mm, [12]\.\d mm from the front edge")
        self.assertEqual(overlay.shape[:2], (170 * PX, 170 * PX))

    def test_debug_image_marks_the_chosen_ends(self):
        self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertEqual(self.debug.shape[:2], (170 * PX, 170 * PX))
        dot = photo.END_DOT
        x, y = round(77.5 * PX), round(94 * PX)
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
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cv2.imwrite(str(d / "other.png"), photo_with_wires(self.WIRES))
            (d / "truth.json").write_text("{}")
            code, out = capture(main, ["perceive_photo.py", str(d / "other.png"), "--truth",
                                       str(d / "truth.json"), "--out", str(d / "o.png")])
        self.assertEqual(code, 2)
        self.assertIn("not in", out)

    def test_default_overlay_and_debug_images_go_to_the_debug_dir(self):
        orig = perceive_photo.DEBUG_DIR
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                perceive_photo.DEBUG_DIR = d / "debug"
                cv2.imwrite(str(d / "01_baseline.png"), photo_with_wires(self.WIRES))
                (d / "truth.json").write_text(json.dumps({"01_baseline.png": {"T3": "red wire", "T4": "blue wire"}}))
                capture(main, ["perceive_photo.py", str(d / "01_baseline.png"), "--truth", str(d / "truth.json")])
                written = sorted(f.name for f in (d / "debug").iterdir())
        finally:
            perceive_photo.DEBUG_DIR = orig
        self.assertEqual(written, ["01_baseline_ends.png", "01_baseline_shape.png"])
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
