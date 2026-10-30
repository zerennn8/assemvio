"""Paper normalization: blank paper at board mm [120,40]-[130,50] is scaled to (190,190,190) per frame."""
import unittest

import cv2
import numpy as np

from assemvio.board import Board
from assemvio.normalize import (PAPER_PATCH_MM, PAPER_TARGET, PaperNormalizer, normalize_paper, paper_gains,
                                  warp_board)
from assemvio.vision.rig import _fit, _gray, render_overlay, rig_report, run_live
from assemvio.vision.paper_board import board_dict
from tests.test_check_rig import warped_page
from tests.test_check_rig_live import FakeCap, capture

PX = 4   # panel px per board mm


def panel(paper_bgr, size_mm=170):
    """A synthetic warped board: uniform tinted paper with a distinct 'part' colour elsewhere."""
    img = np.empty((size_mm * PX, size_mm * PX, 3), np.uint8)
    img[:] = paper_bgr
    img[100 * PX:110 * PX, 20 * PX:30 * PX] = (30, 60, 200)
    return img


def patch(img, inset=0):
    x0, y0, x1, y1 = PAPER_PATCH_MM
    return img[(y0 + inset) * PX:(y1 - inset) * PX, (x0 + inset) * PX:(x1 - inset) * PX]


class GainTest(unittest.TestCase):
    def test_constants_are_the_ones_asked_for(self):
        self.assertEqual(PAPER_PATCH_MM, (120, 40, 130, 50))
        self.assertEqual(PAPER_TARGET, 190)

    def test_per_channel_gains_map_the_paper_to_190(self):
        gains, why = paper_gains(panel((170, 200, 230)), PX)
        self.assertIsNone(why)
        np.testing.assert_allclose(gains, [190 / 170, 190 / 200, 190 / 230], rtol=1e-6)

    def test_normalized_paper_is_190_grey_and_the_rest_is_scaled_by_the_same_gains(self):
        out, gains, _ = normalize_paper(panel((170, 200, 230)), PX)
        np.testing.assert_allclose(patch(out).reshape(-1, 3).mean(0), [190, 190, 190], atol=1)
        np.testing.assert_allclose(out[105 * PX, 25 * PX], np.array([30, 60, 200]) * gains, atol=1)

    def test_values_are_clipped_not_wrapped(self):
        out, _, _ = normalize_paper(panel((100, 100, 100)), PX)    # gain 1.9 pushes the red part past 255
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out[105 * PX, 25 * PX, 2], 255)

    def test_grayscale_frames_get_one_gain(self):
        g = np.full((170 * PX, 170 * PX), 100, np.uint8)
        out, gains, _ = normalize_paper(g, PX)
        self.assertEqual(out.ndim, 2)
        self.assertAlmostEqual(float(out.mean()), 190, delta=1)


class SkipTest(unittest.TestCase):
    def test_a_hand_over_the_patch_skips_the_frame(self):
        img = panel((170, 200, 230))
        patch(img)[:, :5 * PX] = (20, 20, 20)       # left half (5 of 10 mm) of the patch covered
        out, gains, why = normalize_paper(img, PX)
        self.assertIsNone(out)
        self.assertIsNone(gains)
        self.assertIn("occluded", why)

    def test_a_hand_covering_the_whole_patch_is_uniform_but_too_dark(self):
        img = panel((170, 200, 230))
        patch(img)[:] = (40, 45, 50)
        out, _, why = normalize_paper(img, PX)
        self.assertIsNone(out)
        self.assertIn("too dark", why)

    def test_texture_in_the_patch_skips_the_frame(self):
        img = panel((170, 200, 230))
        rng = np.random.default_rng(0)
        patch(img)[:] = rng.integers(120, 250, patch(img).shape, dtype=np.uint8)
        self.assertIsNone(normalize_paper(img, PX)[0])

    def test_sensor_noise_is_not_occlusion(self):
        img = panel((170, 200, 230)).astype(np.int16)
        rng = np.random.default_rng(1)
        img += rng.normal(0, 3, img.shape).astype(np.int16)
        self.assertIsNotNone(normalize_paper(np.clip(img, 0, 255).astype(np.uint8), PX)[0])

    def test_a_black_patch_cannot_divide_by_zero(self):
        img = panel((170, 200, 230))
        patch(img)[:] = 0
        self.assertIsNone(normalize_paper(img, PX)[0])

    def test_patch_outside_the_image_skips(self):
        out, _, why = normalize_paper(np.full((100, 100, 3), 200, np.uint8), PX)
        self.assertIsNone(out)
        self.assertTrue(why)


def occluded(img):
    img = img.copy()
    patch(img)[:, :5 * PX] = (20, 20, 20)       # half the patch under a hand: high std
    return img


class ReuseLastGainsTest(unittest.TestCase):
    def test_an_occluded_frame_reuses_the_last_good_gains(self):
        n = PaperNormalizer()
        _, good, _ = n(panel((170, 200, 230)), PX)
        out, gains, why = n(occluded(panel((170, 200, 230))), PX)
        np.testing.assert_array_equal(gains, good)
        self.assertIn("reused", why)
        self.assertIn("occluded", why)
        np.testing.assert_allclose(out[10 * PX, 10 * PX], [190, 190, 190], atol=1)   # paper away from the hand

    def test_with_no_good_frame_yet_the_frame_is_still_skipped(self):
        out, gains, why = PaperNormalizer()(occluded(panel((170, 200, 230))), PX)
        self.assertIsNone(out)
        self.assertIsNone(gains)
        self.assertIn("occluded", why)

    def test_a_good_frame_replaces_the_gains(self):
        n = PaperNormalizer()
        n(panel((170, 200, 230)), PX)
        _, gains, why = n(panel((100, 100, 100)), PX)
        self.assertIsNone(why)
        np.testing.assert_allclose(gains, [1.9] * 3)

    def test_a_too_dark_patch_also_reuses(self):
        n = PaperNormalizer()
        n(panel((170, 200, 230)), PX)
        img = panel((170, 200, 230))
        patch(img)[:] = (40, 45, 50)
        self.assertIn("reused", n(img, PX)[2])


class RealGeometryTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())
        self.frame = cv2.cvtColor(warped_page(), cv2.COLOR_GRAY2BGR)
        _, self.H_board2img = _fit(_gray(self.frame), self.board)

    def test_the_patch_is_blank_paper_on_the_printed_board(self):
        warped = warp_board(self.frame, self.H_board2img, self.board, PX)
        self.assertEqual(warped.shape[:2], (170 * PX, 170 * PX))
        p = patch(warped, inset=1).reshape(-1, 3)
        self.assertGreater(p.mean(), 230)
        self.assertLess(p.std(0).max(), 6)

    def test_page_white_normalizes_to_190(self):
        out, gains, _ = normalize_paper(warp_board(self.frame, self.H_board2img, self.board, PX), PX)
        np.testing.assert_allclose(patch(out, inset=1).reshape(-1, 3).mean(0), [190] * 3, atol=2)

    def test_overlay_adds_a_normalized_panel_beside_the_raw_one(self):
        report = rig_report(self.frame, self.board)
        out = render_overlay(self.frame, self.board, report)
        side = 170 * PX
        raw_w = round(self.frame.shape[1] * side / self.frame.shape[0])
        self.assertEqual(out.shape[1], raw_w + 2 * side)
        raw_panel, norm_panel = out[:, raw_w:raw_w + side], out[:, raw_w + side:]
        p = lambda im: patch(im, inset=2).reshape(-1, 3).mean()
        self.assertGreater(p(raw_panel), 230)
        self.assertAlmostEqual(p(norm_panel), 190, delta=2)

    def test_overlay_survives_an_occluded_patch_and_says_so(self):
        frame = self.frame.copy()
        cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (255, 255, 255), 0)
        warped_pt = cv2.perspectiveTransform(np.array([[[125.0, 45.0]]], np.float32), self.H_board2img)[0, 0]
        cv2.circle(frame, (round(warped_pt[0]), round(warped_pt[1])), 25, (20, 20, 20), -1)
        report = rig_report(frame, self.board)
        out = render_overlay(frame, self.board, report)
        side = 170 * PX
        norm_panel = out[:, -side:]
        self.assertLess(patch(norm_panel, inset=2).mean(), 100)    # skipped: dark placeholder, not paper

    def occluded_frame(self):
        frame = self.frame.copy()
        pt = cv2.perspectiveTransform(np.array([[[125.0, 45.0]]], np.float32), self.H_board2img)[0, 0]
        cv2.circle(frame, (round(pt[0]), round(pt[1])), 25, (20, 20, 20), -1)
        return frame

    def test_overlay_with_a_normalizer_reuses_the_last_gains_on_an_occluded_patch(self):
        n = PaperNormalizer()
        render_overlay(self.frame, self.board, rig_report(self.frame, self.board), normalizer=n)
        frame = self.occluded_frame()
        out = render_overlay(frame, self.board, rig_report(frame, self.board), normalizer=n)
        norm_panel = out[:, -170 * PX:]
        self.assertAlmostEqual(norm_panel[20 * PX:30 * PX, 60 * PX:70 * PX].mean(), 190, delta=3)  # paper, normalized

    def test_run_live_carries_gains_from_frame_to_frame(self):
        shown, keys, t = [], iter([0, ord("q")]), iter([0.0, 1.1])
        capture(run_live, FakeCap([self.frame, self.occluded_frame()]), self.board, show=shown.append,
                key=lambda: next(keys), clock=lambda: next(t), out_dir=".", stamp=lambda: "x",
                screen=(100000, 100000))
        norm_panel = shown[1][:, -170 * PX:]
        self.assertAlmostEqual(norm_panel[20 * PX:30 * PX, 60 * PX:70 * PX].mean(), 190, delta=3)


if __name__ == "__main__":
    unittest.main()
