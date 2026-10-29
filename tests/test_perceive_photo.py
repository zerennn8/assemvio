"""perceive_photo: warp + normalize (existing code) -> segment -> zone by overlap, color with the ends cut off."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from knowforge.board import Board
from knowforge.observe import Detection
from scripts import perceive_photo
from scripts.perceive_photo import assign_zone, main, wire_color
from scripts.make_paper_board import board_dict
from tests.test_check_rig import board_px, warped_page
from tests.test_perceive import capture

PX = perceive_photo.SEG_PX_PER_MM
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
        from knowforge import observe
        self.assertIs(perceive_photo.classify_color, observe.classify_color)


class AssignZoneTest(unittest.TestCase):
    def setUp(self):
        self.zones = Board.from_dict(board_dict()).zones   # T3 = (75.5, 86, 79.5, 92): 4 x 6 mm

    def mask_mm(self, x0, y0, x1, y1):
        m = np.zeros((170 * PX, 170 * PX), bool)
        m[round(y0 * PX):round(y1 * PX), round(x0 * PX):round(x1 * PX)] = True
        return m

    def test_largest_overlap_wins(self):
        zone, frac = assign_zone(self.mask_mm(76.5, 80, 79.5, 92), self.zones, PX)   # 3 of 4 mm wide, full height
        self.assertEqual(zone, "T3")
        self.assertAlmostEqual(frac, 0.75, places=2)

    def test_a_wire_across_two_zones_goes_to_the_one_it_covers_more(self):
        zone, _ = assign_zone(self.mask_mm(77.5, 86, 82.0, 92), self.zones, PX)   # 2 mm of T3, 1.5 of T4
        self.assertEqual(zone, "T3")

    def test_under_30_percent_is_no_zone(self):
        zone, frac = assign_zone(self.mask_mm(75.5, 86, 76.5, 92), self.zones, PX)  # 1 of 4 mm: 25%
        self.assertIsNone(zone)
        self.assertAlmostEqual(frac, 0.25, places=2)


def photo_with_wires(wires):
    """The synthetic camera view of the printed board, with wires painted on: [(x_mm, color)], each running
    from inside its zone (y 91) up to y 55, black shrouds over the last 6 mm at both ends."""
    img = cv2.cvtColor(warped_page(), cv2.COLOR_GRAY2BGR)
    for x, color in wires:
        for (y0, y1), c in (((91, 55), SHROUD), ((85, 61), color)):
            p0, p1 = board_px(x, y0), board_px(x, y1)
            cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), c, 7)
    return img


def fake_segment(wires):
    """Stands in for perceive.segment: one 'wire' mask per painted wire, drawn in warped-panel px."""
    def segment(image, prompts):
        assert image.shape[:2] == (170 * PX, 170 * PX), image.shape
        out = []
        if "wire" in prompts:
            for x, _ in wires:
                m = np.zeros(image.shape[:2], np.uint8)
                cv2.line(m, (round(x * PX), round(91 * PX)), (round(x * PX), round(55 * PX)), 1, round(2.5 * PX))
                out.append(Detection("wire", m > 0, 0.9))
        return out
    return segment


class MainTest(unittest.TestCase):
    WIRES = [(77.5, RED), (82.5, BLUE)]    # into T3 and T4

    def run_main(self, truth, wires=WIRES):
        orig = perceive_photo.segment
        perceive_photo.segment = fake_segment(wires)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                cv2.imwrite(str(d / "01_baseline.png"), photo_with_wires(wires))
                (d / "truth.json").write_text(json.dumps({"01_baseline.png": truth}))
                code, out = capture(main, ["perceive_photo.py", str(d / "01_baseline.png"), "--truth",
                                           str(d / "truth.json"), "--out", str(d / "overlay.png")])
                overlay = cv2.imread(str(d / "overlay.png"))
        finally:
            perceive_photo.segment = orig
        return code, out, overlay

    def test_prints_each_zone_against_truth_and_passes(self):
        code, out, overlay = self.run_main({"T3": "red wire", "T4": "blue wire"})
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"T3 = red wire\s.*PASS")
        self.assertRegex(out, r"T4 = blue wire\s.*PASS")
        for z in ("T1", "T2", "T5", "T6"):
            self.assertRegex(out, rf"{z} = empty\s.*PASS")
        self.assertEqual(overlay.shape[:2], (170 * PX, 170 * PX))

    def test_a_wrong_color_fails_its_zone_and_the_exit_code(self):
        code, out, _ = self.run_main({"T3": "blue wire", "T4": "blue wire"})
        self.assertEqual(code, 1)
        self.assertRegex(out, r"T3 = red wire\s.*truth blue wire.*FAIL")

    def test_wires_where_truth_says_empty_fail(self):
        code, out, _ = self.run_main({})          # {} is a real entry: every zone empty
        self.assertEqual(code, 1)
        self.assertRegex(out, r"T3 = red wire\s.*truth empty.*FAIL")

    def test_a_photo_missing_from_truth_is_an_error(self):
        orig = perceive_photo.segment
        perceive_photo.segment = fake_segment(self.WIRES)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                cv2.imwrite(str(d / "other.png"), photo_with_wires(self.WIRES))
                (d / "truth.json").write_text("{}")
                code, out = capture(main, ["perceive_photo.py", str(d / "other.png"), "--truth",
                                           str(d / "truth.json"), "--out", str(d / "o.png")])
        finally:
            perceive_photo.segment = orig
        self.assertEqual(code, 2)
        self.assertIn("not in", out)

    def test_uses_the_existing_warp_and_normalization(self):
        from knowforge import normalize
        from scripts import check_rig
        self.assertIs(perceive_photo.warp_board, normalize.warp_board)
        self.assertIs(perceive_photo.normalize_paper, normalize.normalize_paper)
        self.assertIs(perceive_photo._fit, check_rig._fit)


if __name__ == "__main__":
    unittest.main()
