"""Edge width (10-90% rise across marker edges) and rho_eff = rho * edge_w_1x / w, the gate digital zoom can't fool."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board
from scripts import camera_settings, check_rig
from assemvio import camera
from assemvio.vision import rig
from assemvio.vision.rig import _find_markers, edge_width, rig_report, rho_ok, run_live
from scripts.check_rig import main
from assemvio.vision.paper_board import board_dict
from tests.test_camera_settings import ZoomCap
from tests.test_check_rig import warped_page
from tests.test_check_rig_live import FakeCap, bgr, capture


def square(blur_sigma=0.0, side=120, size=400):
    """A black square on white, corners clockwise from top-left, optionally Gaussian-blurred."""
    img = np.full((size, size), 230, np.uint8)
    x0 = (size - side) // 2
    img[x0:x0 + side, x0:x0 + side] = 20
    if blur_sigma:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    c = np.array([[x0, x0], [x0 + side, x0], [x0 + side, x0 + side], [x0, x0 + side]], np.float32) - 0.5
    return img, {7: c}


def zoomed(img, k):
    """What a camera's digital zoom does: same scene, every pixel stretched k times (no new detail)."""
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)


class EdgeWidthTest(unittest.TestCase):
    def test_a_gaussian_blurred_edge_measures_2_56_sigma(self):
        img, corners = square(blur_sigma=3.0)
        w, widths = edge_width(img, corners)
        self.assertEqual(len(widths), 12)                       # 4 edges x 3 profiles
        self.assertAlmostEqual(w, 2.563 * 3.0, delta=0.5)        # 10-90% of a blurred step = 2.563 sigma

    def test_a_sharp_edge_is_about_a_pixel(self):
        w, _ = edge_width(*square())
        self.assertLess(w, 1.5)

    def test_digital_zoom_stretches_w_by_the_zoom_factor(self):
        img, corners = square(blur_sigma=2.0)
        w1, _ = edge_width(img, corners)
        # INTER_LINEAR maps pixel centre x to 3x + 1; corners here are on pixel edges (x - 0.5)
        w3, _ = edge_width(zoomed(img, 3), {7: (corners[7] + 0.5) * 3 - 0.5})
        self.assertAlmostEqual(w3 / w1, 3.0, delta=0.4)

    def test_no_edge_no_width(self):
        flat = np.full((400, 400), 128, np.uint8)
        self.assertEqual(edge_width(flat, square()[1]), (None, []))

    def test_works_on_the_detected_markers_of_the_printed_board(self):
        gray = warped_page()
        w, widths = edge_width(gray, _find_markers(gray))
        self.assertEqual(len(widths), 4 * 4 * 3)
        self.assertTrue(0.5 < w < 4, w)


class RhoEffTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())
        self.page = warped_page()
        self.w1 = edge_width(self.page, _find_markers(self.page))[0]
        # main() falls back to edge_w_1x in config/camera.json; this machine's real file must not leak in
        # (open_camera reads camera.CAMERA_CONFIG; main() reads check_rig's own import of it)
        self._orig_config = camera.CAMERA_CONFIG, check_rig.CAMERA_CONFIG
        camera.CAMERA_CONFIG = check_rig.CAMERA_CONFIG = Path("no-such-dir") / "camera.json"

    def tearDown(self):
        camera.CAMERA_CONFIG, check_rig.CAMERA_CONFIG = self._orig_config

    def test_rho_eff_is_rho_times_baseline_over_w(self):
        r = rig_report(self.page, self.board, baseline_w=2 * self.w1)
        self.assertAlmostEqual(r["w"], self.w1)
        self.assertAlmostEqual(r["rho_eff"], r["rho"] * 2 * self.w1 / self.w1)

    def test_digital_zoom_raises_rho_but_not_rho_eff(self):
        lens = cv2.GaussianBlur(self.page, (0, 0), 1.5)        # a real camera's edges are a few px wide at 1x
        w1 = edge_width(lens, _find_markers(lens))[0]
        r1 = rig_report(lens, self.board, baseline_w=w1)
        r2 = rig_report(zoomed(lens, 2), self.board, baseline_w=w1)
        self.assertAlmostEqual(r2["rho"] / r1["rho"], 2.0, delta=0.05)
        self.assertAlmostEqual(r2["rho_eff"], r1["rho_eff"], delta=0.15 * r1["rho_eff"])

    def test_on_pixel_sharp_edges_zoom_overshoots_w_so_rho_eff_errs_low(self):
        # At ~1.5 px the pixel grid sets part of w, and upscaling adds its own ramp: w grows more than the zoom.
        # The error is toward FAIL, never toward a false PASS.
        r1 = rig_report(self.page, self.board, baseline_w=self.w1)
        r2 = rig_report(zoomed(self.page, 2), self.board, baseline_w=self.w1)
        self.assertLessEqual(r2["rho_eff"], r1["rho_eff"])

    def test_gate_is_on_rho_eff_not_rho(self):
        r = rig_report(self.page, self.board, baseline_w=self.w1 / 2)     # same rho, half the effective detail
        self.assertGreater(r["rho"], check_rig.MIN_RHO_EFF)
        self.assertLess(r["rho_eff"], check_rig.MIN_RHO_EFF)
        self.assertFalse(rho_ok(r))
        good = rig_report(self.page, self.board, baseline_w=self.w1)
        self.assertTrue(rho_ok(good))
        self.assertFalse(rho_ok(good, min_rho_eff=good["rho_eff"] + 0.1))

    def test_without_a_baseline_there_is_no_rho_eff_and_no_pass(self):
        r = rig_report(self.page, self.board)
        self.assertIsNotNone(r["rho"])
        self.assertIsNone(r["rho_eff"])
        self.assertFalse(rho_ok(r))

    def test_file_mode_gates_on_rho_eff_and_prints_it(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.png"
            cv2.imwrite(str(path), self.page)
            ok, out = capture(main, ["check_rig.py", str(path), "--baseline-w", f"{self.w1:.4f}"])
            bad, bad_out = capture(main, ["check_rig.py", str(path), "--baseline-w", f"{self.w1 / 2:.4f}"])
        self.assertEqual((ok, bad), (0, 1))
        self.assertIn("rho_eff", out)
        self.assertIn("PASS", out)
        self.assertIn("FAIL", bad_out)

    def test_file_mode_without_a_baseline_fails_and_says_how_to_get_one(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.png"
            cv2.imwrite(str(path), self.page)
            code, out = capture(main, ["check_rig.py", str(path)])
        self.assertEqual(code, 1)
        self.assertIn("baseline-w", out)


class SettleTest(unittest.TestCase):
    def test_no_readings_for_3_s_after_a_zoom_change(self):
        frame, calls = bgr(warped_page()), []
        real = rig.rig_report
        rig.rig_report = lambda img, board, **k: calls.append(1) or real(img, board, **k)
        ticks = iter([0.0, 0.5, 1.5, 2.9, 3.1, 3.2, 4.2])     # start, then one per frame
        keys = iter([0, 0, 0, 0, 0, ord("q")])
        try:
            _, out = capture(run_live, FakeCap([frame]), Board.from_dict(board_dict()), show=lambda i: None,
                             key=lambda: next(keys), clock=lambda: next(ticks), out_dir=Path("."),
                             stamp=lambda: "x", settle_s=3.0)
        finally:
            rig.rig_report = real
        self.assertEqual(len(calls), 2)                 # t=3.1 and t=4.2 (a second later); none before 3 s
        self.assertIn("settling", out)

    def test_main_holds_3_s_after_zoom_and_passes_the_baseline(self):
        seen = []
        orig = (check_rig.open_camera, check_rig.run_live, check_rig.Board.load, check_rig.CAMERA_CONFIG)
        check_rig.open_camera = lambda idx, factory=None, min_rows=None, size=None: ZoomCap(100, 500, 100)
        check_rig.run_live = lambda cap, board, **k: seen.append(k) or 0
        check_rig.Board.load = classmethod(lambda cls, p: Board.from_dict(board_dict()))
        with tempfile.TemporaryDirectory() as d:
            check_rig.CAMERA_CONFIG = Path(d) / "camera.json"
            check_rig.CAMERA_CONFIG.write_text(json.dumps({"props": {}, "edge_w_1x": 1.7}))
            try:
                capture(main, ["check_rig.py", "--live", "--zoom", "450"])
                capture(main, ["check_rig.py", "--live"])
                capture(main, ["check_rig.py", "--live", "--baseline-w", "2.5"])
            finally:
                check_rig.open_camera, check_rig.run_live, check_rig.Board.load, check_rig.CAMERA_CONFIG = orig
        self.assertEqual([(k["settle_s"], k["baseline_w"]) for k in seen], [(3.0, 1.7), (0.0, 1.7), (0.0, 2.5)])

    def test_an_explicit_zoom_in_camera_json_also_holds(self):
        seen = []
        orig = (check_rig.open_camera, check_rig.run_live, check_rig.Board.load, check_rig.CAMERA_CONFIG)
        check_rig.open_camera = lambda idx, factory=None, min_rows=None, size=None: ZoomCap(100, 500, 100)
        check_rig.run_live = lambda cap, board, **k: seen.append(k) or 0
        check_rig.Board.load = classmethod(lambda cls, p: Board.from_dict(board_dict()))
        with tempfile.TemporaryDirectory() as d:
            check_rig.CAMERA_CONFIG = Path(d) / "camera.json"
            check_rig.CAMERA_CONFIG.write_text(json.dumps({"props": {"zoom": 300}, "zoom_explicit": True}))
            try:
                capture(main, ["check_rig.py", "--live"])
            finally:
                check_rig.open_camera, check_rig.run_live, check_rig.Board.load, check_rig.CAMERA_CONFIG = orig
        self.assertEqual(seen[0]["settle_s"], 3.0)


class BaselineCommandTest(unittest.TestCase):
    def test_baseline_measures_at_zoom_100_writes_edge_w_1x_and_restores_zoom(self):
        page = bgr(warped_page())
        cap = ZoomCap(100, 500, 300)
        cap.frames = [page]
        want = edge_width(warped_page(), _find_markers(warped_page()))[0]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text(json.dumps({"props": {"exposure": -6.0}}))
            w, out = capture(camera_settings.measure_baseline_w, cap, Board.from_dict(board_dict()), path,
                             settle_s=0, frames=3)
            data = json.loads(path.read_text())
        self.assertAlmostEqual(w, want, places=3)
        self.assertAlmostEqual(data["edge_w_1x"], want, places=3)
        self.assertEqual(data["props"], {"exposure": -6.0})              # rest of the file kept
        self.assertEqual(cap.values[camera.PROPS["zoom"]], 300)   # put back
        self.assertIn("edge_w_1x", out)

    def test_baseline_refuses_when_markers_are_not_seen(self):
        cap = ZoomCap(100, 500, 100)
        cap.frames = [np.full((600, 800, 3), 200, np.uint8)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            with self.assertRaises(check_rig.RigError):
                capture(camera_settings.measure_baseline_w, cap, Board.from_dict(board_dict()), path,
                        settle_s=0, frames=2)
            self.assertFalse(path.exists())

    def test_save_keeps_an_existing_edge_w_1x(self):
        from tests.test_camera_settings import PropsCap, REAL
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text(json.dumps({"props": {}, "edge_w_1x": 1.9}))
            capture(camera_settings.save, factory=lambda i, b: PropsCap(REAL), path=path)
            self.assertEqual(json.loads(path.read_text())["edge_w_1x"], 1.9)


if __name__ == "__main__":
    unittest.main()
