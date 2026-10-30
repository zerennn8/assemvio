"""Paper board: one letter page that is the whole workpiece board, and a config that matches it to the mm."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board, estimate_homography
from assemvio.observe import Detection, observe
from assemvio.vision.markers import DPI
from assemvio.vision.paper_board import BOARD_ORIGIN_MM, CONFIG, ZONE_IDS, board_dict, build_page
from tests.test_make_markers import dark_runs, marker_sides

ROOT = Path(__file__).resolve().parent.parent
TRUTH = ROOT / "test_photos" / "truth.json"
PX_PER_MM = DPI / 25.4


OX, OY = BOARD_ORIGIN_MM


def page_px(x_mm, y_mm):
    """Board mm -> page px (the board sits at BOARD_ORIGIN_MM on the letter page)."""
    return (OX + x_mm) * PX_PER_MM, (OY + y_mm) * PX_PER_MM


def to_board_mm(H_img2board, x, y):
    p = H_img2board @ np.array([x, y, 1.0])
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
        self.assertTrue(OX + min(xs) - self.board.marker_size_mm / 2 >= 10)   # clear of the printer's dead margin
        self.assertTrue(OY + min(ys) - self.board.marker_size_mm / 2 >= 10)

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
        H_img2board = estimate_homography(self.img, self.board)
        self.assertIsNotNone(H_img2board)
        for t, (x0, y0, x1, y1) in self.board.zones.items():
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            got = to_board_mm(H_img2board, *page_px(cx, cy))
            self.assertLess(np.hypot(*(got - (cx, cy))), 0.5, t)

    def test_zone_outlines_are_printed_where_the_config_says(self):
        # Each zone's left and right edges show up as dark runs across its middle row. Slots are
        # occlusion rects (5 x 18 mm, touching) and are not printed.
        for t, (x0, y0, x1, y1) in self.board.zones.items():
            row = self.img[round(page_px(0, (y0 + y1) / 2)[1])]
            runs = [r / PX_PER_MM - OX for r in dark_runs(row)]
            self.assertTrue(any(abs(r - x0) < 0.5 for r in runs), t)
            self.assertTrue(any(abs(r - x1) < 0.5 for r in runs), t)

    def test_wire_drawn_into_t4_is_observed_in_t4(self):
        # End to end on the page: a wire inserted at T4's zone, routed down off the zone row.
        H_img2board = estimate_homography(self.img, self.board)
        zx0, zy0, zx1, zy1 = self.board.zones["T4"]
        mask = np.zeros(self.img.shape, bool)
        cx = (zx0 + zx1) / 2
        xa, ya = page_px(cx - 1.5, zy0 + 2)
        xb, yb = page_px(cx + 1.5, zy0 + 60)
        mask[round(ya):round(yb), round(xa):round(xb)] = True
        obs = observe([Detection("red wire", mask, 0.9)], H_img2board, self.board)
        self.assertEqual(set(obs.occupied), {"T4"})

    def test_ruler_is_100_true_millimetres_at_the_configured_spot(self):
        x0, y, length = self.layout["ruler_x0"], self.layout["ruler_y"], self.layout["ruler_mm"]
        self.assertEqual(length, 100)
        self.assertAlmostEqual(x0 / PX_PER_MM - OX, 35, delta=0.1)
        self.assertAlmostEqual(y / PX_PER_MM - OY, 125, delta=0.1)
        span = self.img[:, x0 - 20: x0 + round(length * PX_PER_MM) + 20]
        ticks = dark_runs(span[y + round(1 * PX_PER_MM)])
        self.assertEqual(len(ticks), length + 1)
        self.assertAlmostEqual((ticks[-1] - ticks[0]) / PX_PER_MM, length, delta=0.1)

    def test_board_is_170_mm_square_centred_on_the_letter_page(self):
        d = board_dict()
        self.assertEqual((d["width_mm"], d["height_mm"]), (170, 170))
        self.assertAlmostEqual(OX, (215.9 - 170) / 2, places=6)
        self.assertAlmostEqual(OY, (279.4 - 170) / 2, places=6)
        # Marker edges sit on the board's corners: top-left corners (0,0) (140,0) (140,140) (0,140).
        for k, (x, y) in {0: (0, 0), 1: (140, 0), 2: (140, 140), 3: (0, 140)}.items():
            self.assertEqual(self.board.markers[k], (x + 15, y + 15))

    def test_config_has_the_specified_zones_strip_park_and_polarity(self):
        d = board_dict()
        self.assertEqual(d["zones"]["T1"], [65.5, 86, 69.5, 92])
        self.assertEqual(d["zones"]["T6"], [90.5, 86, 94.5, 92])
        self.assertEqual(d["strip_body"], [65, 76, 105, 86])
        self.assertEqual(d["battery_park"], [54, 32, 116, 68])
        self.assertEqual(d["polarity"], {"T1": "+ (red lead)", "T2": "- (black lead)"})

    def test_slots_are_5_by_18_occlusion_rects_around_each_zone(self):
        d = board_dict()
        for t in ZONE_IDS:
            zx0, _, zx1, _ = d["zones"][t]
            xi = (zx0 + zx1) / 2
            self.assertEqual(d["slots"][t], [xi - 2.5, 76, xi + 2.5, 94])
            self.assertEqual(d["zones"][t][3] - d["zones"][t][1], 6)   # zones stay 4 x 6 for detection
            self.assertEqual(d["zones"][t][2] - d["zones"][t][0], 4)

    def test_ruler_in_config_is_100_mm_at_y_125(self):
        self.assertEqual(board_dict()["ruler"],
                         {"from": [35, 125], "to": [135, 125], "length_mm": 100, "tol_mm": 1})

    def test_strip_body_and_battery_park_outlines_are_printed_where_the_config_says(self):
        d = board_dict()
        for name in ("strip_body", "battery_park"):
            x0, y0, x1, y1 = d[name]
            row = self.img[round(page_px(0, y0 + 2)[1])]    # a row just inside the top edge, clear of labels
            runs = [r / PX_PER_MM - OX for r in dark_runs(row)]
            self.assertTrue(any(abs(r - x0) < 0.5 for r in runs), name)
            self.assertTrue(any(abs(r - x1) < 0.5 for r in runs), name)
            col = self.img[:, round(page_px((x0 + x1) / 2 + 3, 0)[0])]
            runs = [r / PX_PER_MM - OY for r in dark_runs(col)]
            self.assertTrue(any(abs(r - y0) < 0.5 for r in runs), name)
            self.assertTrue(any(abs(r - y1) < 0.5 for r in runs), name)

    def test_7_5_mm_white_margin_around_each_marker(self):
        # Nothing printed within 7.5 mm of a marker's edge, ruler and its labels included.
        m, ring = 30, 7.5
        for k, (x, y) in {0: (0, 0), 1: (140, 0), 2: (140, 140), 3: (0, 140)}.items():
            xa, ya = page_px(x - ring, y - ring)
            xb, yb = page_px(x + m + ring, y + m + ring)
            region = self.img[round(ya):round(yb), round(xa):round(xb)].copy()
            mx0, my0 = page_px(x, y)
            mx1, my1 = page_px(x + m, y + m)
            region[round(my0 - ya):round(my1 - ya), round(mx0 - xa):round(mx1 - xa)] = 255   # the marker itself
            self.assertTrue((region == 255).all(), f"marker {k}")


class BoardLoadsExtrasTest(unittest.TestCase):
    def test_from_dict_loads_ruler_strip_park_and_polarity(self):
        b = Board.from_dict(board_dict())
        self.assertEqual(b.ruler["length_mm"], 100)
        self.assertEqual(b.strip_body, (65, 76, 105, 86))
        self.assertEqual(b.battery_park, (54, 32, 116, 68))
        self.assertEqual(b.polarity, {"T1": "+ (red lead)", "T2": "- (black lead)"})

    def test_boards_without_the_extras_still_load(self):
        d = board_dict()
        for k in ("ruler", "strip_body", "battery_park", "polarity"):
            del d[k]
        b = Board.from_dict(d)
        self.assertIsNone(b.ruler)
        self.assertIsNone(b.strip_body)
        self.assertEqual(b.polarity, {})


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
