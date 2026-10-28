"""Paper board: one letter page that is the whole workpiece board, and a config that matches it to the mm."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from knowforge.board import Board, estimate_homography
from knowforge.observe import Detection, observe
from scripts.make_markers import DPI
from scripts.make_paper_board import CONFIG, ZONE_IDS, board_dict, build_page
from tests.test_make_markers import dark_runs, marker_sides

ROOT = Path(__file__).resolve().parent.parent
TRUTH = ROOT / "test_photos" / "truth.json"
PX_PER_MM = DPI / 25.4


def to_board_mm(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[:2] / p[2]


class PaperBoardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img, cls.layout = build_page()
        cls.board = Board.from_dict(board_dict())

    def test_letter_page_pure_black_and_white(self):
        self.assertEqual(self.img.shape, (3300, 2550))   # 279.4 x 215.9 mm at 300 dpi
        self.assertEqual(set(np.unique(self.img)), {0, 255})

    def test_four_markers_ids_0_to_3_at_the_corners(self):
        sides = marker_sides(self.img)
        self.assertEqual(sorted(sides), [0, 1, 2, 3])
        for side in sides.values():
            self.assertAlmostEqual(side, self.board.marker_size_mm * PX_PER_MM, delta=1.5)
        xs = [c[0] for c in self.board.markers.values()]
        ys = [c[1] for c in self.board.markers.values()]
        # ArUco order the homography relies on: 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left.
        m = self.board.markers
        self.assertTrue(m[0][0] < m[1][0] and m[3][0] < m[2][0] and m[0][1] < m[3][1] and m[1][1] < m[2][1])
        self.assertTrue(min(xs) - self.board.marker_size_mm / 2 >= 10)   # clear of the printer's dead margin
        self.assertTrue(min(ys) - self.board.marker_size_mm / 2 >= 10)

    def test_six_zones_t1_to_t6(self):
        self.assertEqual(ZONE_IDS, ("T1", "T2", "T3", "T4", "T5", "T6"))
        self.assertEqual(set(self.board.slots), set(ZONE_IDS))
        self.assertEqual(set(self.board.zones), set(ZONE_IDS))
        for t in ZONE_IDS:
            zx0, zy0, zx1, zy1 = self.board.zones[t]
            sx0, sy0, sx1, sy1 = self.board.slots[t]
            self.assertTrue(sx0 <= zx0 < zx1 <= sx1 and sy0 <= zy0 < zy1 <= sy1, t)

    def test_config_file_matches_the_page(self):
        with open(CONFIG) as f:
            self.assertEqual(json.load(f), board_dict())

    def test_homography_from_the_page_lands_on_the_zones(self):
        # Treat the rendered page as a perfect camera frame: zone centres must map back to config mm.
        H = estimate_homography(self.img, self.board)
        self.assertIsNotNone(H)
        for t, (x0, y0, x1, y1) in self.board.zones.items():
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            got = to_board_mm(H, cx * PX_PER_MM, cy * PX_PER_MM)
            self.assertLess(np.hypot(*(got - (cx, cy))), 0.5, t)

    def test_zone_outlines_are_printed_where_the_config_says(self):
        # The slot rect's left and right edges show up as dark runs across the slot's middle row.
        for t, (x0, y0, x1, y1) in self.board.slots.items():
            row = self.img[round((y0 + y1) / 2 * PX_PER_MM)]
            runs = [r / PX_PER_MM for r in dark_runs(row)]
            self.assertTrue(any(abs(r - x0) < 0.5 for r in runs), t)
            self.assertTrue(any(abs(r - x1) < 0.5 for r in runs), t)

    def test_wire_drawn_into_t4_is_observed_in_t4(self):
        # End to end on the page: a wire inserted at T4's zone, routed down off the zone row.
        H = estimate_homography(self.img, self.board)
        zx0, zy0, zx1, zy1 = self.board.zones["T4"]
        mask = np.zeros(self.img.shape, bool)
        cx = (zx0 + zx1) / 2
        mask[round((zy0 + 2) * PX_PER_MM):round((zy0 + 60) * PX_PER_MM),
             round((cx - 2) * PX_PER_MM):round((cx + 2) * PX_PER_MM)] = True
        obs = observe([Detection("red wire", mask, 0.9)], H, self.board)
        self.assertEqual(set(obs.occupied), {"T4"})

    def test_ruler_is_150_true_millimetres(self):
        x0, y, length = self.layout["ruler_x0"], self.layout["ruler_y"], self.layout["ruler_mm"]
        self.assertEqual(length, 150)
        span = self.img[:, x0 - 20: x0 + round(length * PX_PER_MM) + 20]
        ticks = dark_runs(span[y + round(1 * PX_PER_MM)])
        self.assertEqual(len(ticks), length + 1)
        self.assertAlmostEqual((ticks[-1] - ticks[0]) / PX_PER_MM, length, delta=0.1)


class TruthTemplateTest(unittest.TestCase):
    def test_truth_template_uses_only_paper_board_zones(self):
        with open(TRUTH) as f:
            truth = json.load(f)
        self.assertTrue(truth)
        for photo, parts in truth.items():
            self.assertIsInstance(parts, dict, photo)
            self.assertLessEqual(set(parts), set(ZONE_IDS), photo)
            self.assertTrue(all(isinstance(p, str) and p for p in parts.values()), photo)


if __name__ == "__main__":
    unittest.main()
