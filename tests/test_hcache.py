"""Cached homography: solved only with every marker in view, kept while markers drop out, zone drift checked on re-solve."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board
from assemvio.hcache import MAX_ZONE_SHIFT_MM, HomographyCache, zone_shift_mm
from assemvio.vision import rig
from assemvio.vision.rig import render_overlay, rig_report, run_live
from assemvio.vision.paper_board import board_dict
from tests.test_check_rig import board_px, warped_page
from tests.test_check_rig_live import FakeCap, bgr, capture

PX_PER_MM = 5.0
H1 = np.diag([PX_PER_MM, PX_PER_MM, 1.0])     # board mm -> image px, no rotation


def shifted(H_board2img, dx_px, dy_px=0.0):
    """The same board seen dx_px, dy_px further along in the image (the camera or board was bumped)."""
    return np.array([[1, 0, dx_px], [0, 1, dy_px], [0, 0, 1]], float) @ H_board2img


def covered(img):
    """Marker 3 (board mm (15, 155)) hidden under a white blob."""
    img = img.copy()
    x, y = board_px(15, 155)
    cv2.circle(img, (round(x), round(y)), 120, (255, 255, 255) if img.ndim == 3 else 255, -1)
    return img


def moved(img, dx_px):
    return cv2.warpAffine(img, np.float32([[1, 0, dx_px], [0, 1, 0]]), (img.shape[1], img.shape[0]),
                          borderValue=(255, 255, 255) if img.ndim == 3 else 255)


class ZoneShiftTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())

    def test_same_h_is_zero(self):
        self.assertEqual(zone_shift_mm(self.board, H1, H1)[0], 0.0)

    def test_a_translation_is_px_over_rho_in_mm(self):
        shift, zone = zone_shift_mm(self.board, H1, shifted(H1, 6, 8))   # 10 px at 5 px/mm
        self.assertAlmostEqual(shift, 2.0, places=6)
        self.assertIn(zone, self.board.zones)

    def test_a_board_without_zones_uses_slot_corners(self):
        d = board_dict()
        d["zones"] = {}
        shift, zone = zone_shift_mm(Board.from_dict(d), H1, shifted(H1, 5))
        self.assertAlmostEqual(shift, 1.0, places=6)
        self.assertIn(zone, d["slots"])


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = HomographyCache(Board.from_dict(board_dict()))

    def test_threshold_is_1_mm(self):
        self.assertEqual(MAX_ZONE_SHIFT_MM, 1.0)

    def test_nothing_solved_yet_means_no_h_and_not_cached(self):
        s = self.cache.update(None)
        self.assertIsNone(s.H_board2img)
        self.assertFalse(s.cached)

    def test_a_solve_is_used_as_is(self):
        s = self.cache.update(H1)
        self.assertIs(s.H_board2img, H1)
        self.assertFalse(s.cached)
        self.assertIsNone(s.warning)

    def test_markers_out_keeps_the_last_h(self):
        self.cache.update(H1)
        s = self.cache.update(None)
        self.assertIs(s.H_board2img, H1)
        self.assertTrue(s.cached)

    def test_resolve_within_1_mm_is_quiet(self):
        self.cache.update(H1)
        self.cache.update(None)
        s = self.cache.update(shifted(H1, 4))     # 0.8 mm
        self.assertFalse(s.cached)
        self.assertAlmostEqual(s.shift_mm, 0.8, places=6)
        self.assertIsNone(s.warning)

    def test_resolve_over_1_mm_warns_with_the_shift_and_zone(self):
        self.cache.update(H1)
        self.cache.update(None)
        s = self.cache.update(shifted(H1, 10))    # 2.0 mm
        self.assertRegex(s.warning, r"2\.0 mm")
        self.assertRegex(s.warning, r"T\d")
        self.assertIsNotNone(s.H_board2img)

    def test_after_a_warning_the_new_h_is_the_reference(self):
        self.cache.update(H1)
        self.cache.update(shifted(H1, 10))
        self.assertIsNone(self.cache.update(shifted(H1, 10)).warning)


class RigReportCacheTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())
        self.cache = HomographyCache(self.board)
        self.page = warped_page()

    def test_without_a_cache_nothing_changes(self):
        r = rig_report(covered(self.page), self.board)
        self.assertIsNone(r["H_board2img"])
        self.assertFalse(r["h_cached"])

    def test_dropped_marker_reuses_the_last_h(self):
        good = rig_report(self.page, self.board, hcache=self.cache)
        r = rig_report(covered(self.page), self.board, hcache=self.cache)
        self.assertFalse(good["h_cached"])
        self.assertTrue(r["h_cached"])
        self.assertTrue(np.array_equal(r["H_board2img"], good["H_board2img"]))
        self.assertIn("marker", r["error"])     # still not a measurement: no rho, no pass
        self.assertIsNone(r["rho"])

    def test_a_bumped_board_warns_on_resolve(self):
        rig_report(self.page, self.board, hcache=self.cache)
        rig_report(covered(self.page), self.board, hcache=self.cache)
        r = rig_report(moved(self.page, 15), self.board, hcache=self.cache)    # 15 px at rho 5.3: ~2.8 mm
        self.assertFalse(r["h_cached"])
        self.assertRegex(r["h_warning"], r"mm")
        self.assertGreater(r["h_shift_mm"], 2.0)

    def test_the_same_board_resolves_quietly(self):
        rig_report(self.page, self.board, hcache=self.cache)
        rig_report(covered(self.page), self.board, hcache=self.cache)
        r = rig_report(self.page, self.board, hcache=self.cache)
        self.assertIsNone(r["h_warning"])
        self.assertLess(r["h_shift_mm"], 0.05)


ORANGE = (0, 165, 255)


def has_orange(img):
    return bool(np.all(img == ORANGE, axis=-1).any())


class OverlayAndLiveTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())

    def test_overlay_says_h_cached_only_when_it_is(self):
        cache = HomographyCache(self.board)
        page = bgr(warped_page())
        good = rig_report(page, self.board, hcache=cache)
        frame = covered(page)
        cached = rig_report(frame, self.board, hcache=cache)
        self.assertFalse(has_orange(render_overlay(page, self.board, good)))
        out = render_overlay(frame, self.board, cached)
        self.assertTrue(has_orange(out))
        side = round(self.board.height_mm * rig.PANEL_PX_PER_MM)
        self.assertGreater(out[:, -2 * side:].mean(), 100)    # the warped board is still drawn, not black

    def test_run_live_keeps_h_through_a_dropout_and_prints_the_warning(self):
        page = bgr(warped_page())
        frames = [page, covered(page), moved(page, 15)]
        ticks = iter([0.0, 1.1, 2.2])     # one per frame, a second apart: a report on every frame
        keys = iter([0, 0, ord("q")])
        seen, real = [], rig.rig_report
        rig.rig_report = lambda img, board, **k: seen.append(real(img, board, **k)) or seen[-1]
        try:
            _, out = capture(run_live, FakeCap(frames), self.board, show=lambda i: None, key=lambda: next(keys),
                             clock=lambda: next(ticks), out_dir=Path("."), stamp=lambda: "x")
        finally:
            rig.rig_report = real
        self.assertEqual([r["h_cached"] for r in seen], [False, True, False])
        self.assertIn("H cached", out)
        self.assertRegex(out, r"WARNING.*mm")


if __name__ == "__main__":
    unittest.main()
