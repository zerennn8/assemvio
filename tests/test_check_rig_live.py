"""check_rig live mode: camera open/list, per-frame report, overlay, the keyboard loop. No hardware: fakes."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from knowforge.board import Board
from scripts import check_rig
from scripts.check_rig import (RigError, list_cameras, main, open_camera, render_overlay, rig_report,
                               rig_rho, run_live)
from scripts.make_paper_board import board_dict
from tests.test_check_rig import board_px, warped_page


class FakeCap:
    """Stands in for cv2.VideoCapture: delivers `frames` in turn (the last one repeats)."""
    def __init__(self, frames, opened=True):
        self.frames, self.opened, self.sets, self.released, self.n = frames, opened, {}, False, 0

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.sets[prop] = value
        return True

    def read(self):
        f = self.frames[min(self.n, len(self.frames) - 1)]
        self.n += 1
        return True, f

    def release(self):
        self.released = True


def bgr(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def frame_of(w, h):
    return np.full((h, w, 3), 128, np.uint8)


def capture(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


class OpenCameraTest(unittest.TestCase):
    def test_requests_4k_with_dshow_and_prints_the_delivered_size(self):
        cap, calls = FakeCap([frame_of(3840, 2160)]), []
        got, out = capture(open_camera, 1, lambda i, backend: calls.append((i, backend)) or cap)
        self.assertIs(got, cap)
        self.assertEqual(calls, [(1, cv2.CAP_DSHOW)])
        self.assertEqual((cap.sets[cv2.CAP_PROP_FRAME_WIDTH], cap.sets[cv2.CAP_PROP_FRAME_HEIGHT]), (3840, 2160))
        self.assertIn("3840x2160", out)

    def test_anything_but_2160_rows_fails_loudly_and_releases(self):
        cap = FakeCap([frame_of(1920, 1080)])
        with self.assertRaisesRegex(RigError, "1920x1080.*2160"):
            capture(open_camera, 0, lambda i, b: cap)
        self.assertTrue(cap.released)

    def test_camera_that_will_not_open_fails(self):
        with self.assertRaisesRegex(RigError, "camera 3"):
            capture(open_camera, 3, lambda i, b: FakeCap([], opened=False))


class ListCamerasTest(unittest.TestCase):
    def test_tries_indices_0_to_4_and_prints_each_delivered_size(self):
        caps = {0: FakeCap([frame_of(1280, 720)]), 2: FakeCap([frame_of(3840, 2160)])}
        tried = []

        def factory(i, backend):
            tried.append(i)
            return caps.get(i, FakeCap([], opened=False))

        result, out = capture(list_cameras, factory)
        self.assertEqual(tried, [0, 1, 2, 3, 4])
        self.assertEqual(result, {0: (1280, 720), 1: None, 2: (3840, 2160), 3: None, 4: None})
        self.assertIn("camera 0: 1280x720", out)
        self.assertIn("camera 2: 3840x2160", out)
        self.assertIn("camera 1: not available", out)
        self.assertTrue(all(c.released for c in caps.values()))


class RigReportTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())

    def test_report_on_a_good_frame(self):
        r = rig_report(warped_page(), self.board)
        self.assertEqual(r["ids"], [0, 1, 2, 3])
        self.assertIsNone(r["error"])
        want = np.linalg.norm(board_px(135, 125) - board_px(35, 125)) / 100
        self.assertAlmostEqual(r["rho"], want, delta=0.01 * want)
        self.assertGreater(r["sharpness"], 100)
        self.assertTrue(200 < r["brightness"] < 255)    # a mostly white page

    def test_report_on_a_blank_frame_names_the_problem_instead_of_raising(self):
        r = rig_report(np.full((600, 800), 255, np.uint8), self.board)
        self.assertEqual(r["ids"], [])
        self.assertIsNone(r["rho"])
        self.assertIn("marker", r["error"])

    def test_rho_is_the_same_number_file_mode_uses(self):
        img = warped_page()
        self.assertEqual(rig_report(img, self.board)["rho"], rig_rho(img, self.board))


def has_red(img):
    return bool(((img[..., 2] == 255) & (img[..., 1] == 0) & (img[..., 0] == 0)).any())


class OverlayTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())

    def test_good_frame_has_no_red_banner_and_shows_the_warped_board(self):
        img = bgr(warped_page())
        out = render_overlay(img, self.board, rig_report(img, self.board))
        self.assertFalse(has_red(out))
        self.assertGreaterEqual(out.shape[1], 680)       # raw view + 170 mm board at 4 px/mm

    def test_fewer_than_four_markers_gets_a_red_banner(self):
        img = bgr(warped_page())
        x, y = board_px(15, 155)
        cv2.circle(img, (round(x), round(y)), 120, (255, 255, 255), -1)
        out = render_overlay(img, self.board, rig_report(img, self.board))
        self.assertTrue(has_red(out))

    def test_overlay_works_with_no_markers_at_all(self):
        img = frame_of(800, 600)
        out = render_overlay(img, self.board, rig_report(img, self.board))
        self.assertTrue(has_red(out))


class RunLiveTest(unittest.TestCase):
    def test_s_saves_raw_and_overlay_then_q_quits(self):
        frame = bgr(warped_page())
        keys, shown, t = iter([ord("s"), ord("q")]), [], iter(range(0, 100))
        with tempfile.TemporaryDirectory() as d:
            code, out = capture(run_live, FakeCap([frame]), Board.from_dict(board_dict()),
                                show=lambda img: shown.append(img), key=lambda: next(keys),
                                clock=lambda: float(next(t)), out_dir=Path(d),
                                stamp=lambda: "20261028-120000")
            names = sorted(p.name for p in Path(d).iterdir())
            raw = cv2.imread(str(Path(d) / "20261028-120000.png"))
        self.assertEqual(code, 0)
        self.assertEqual(names, ["20261028-120000.png", "20261028-120000_overlay.png"])
        self.assertTrue(np.array_equal(raw, frame))      # the raw frame is saved untouched
        self.assertTrue(shown)
        self.assertIn("rho", out)

    def test_report_is_refreshed_once_per_second_not_every_frame(self):
        frame = bgr(warped_page())
        calls, keys = [], iter([0, 0, 0, 0, 0, ord("q")])
        real = check_rig.rig_report
        check_rig.rig_report = lambda img, board: calls.append(1) or real(img, board)
        try:
            ticks = iter([0.0, 0.2, 0.4, 0.6, 1.1, 1.2, 1.3])   # reports at t=0 and t=1.1 only
            capture(run_live, FakeCap([frame]), Board.from_dict(board_dict()), show=lambda i: None,
                    key=lambda: next(keys), clock=lambda: next(ticks), out_dir=Path("."), stamp=lambda: "x")
        finally:
            check_rig.rig_report = real
        self.assertEqual(len(calls), 2)


class SaveLocationTest(unittest.TestCase):
    def test_default_save_dir_is_the_gitignored_frames_folder_not_test_photos(self):
        root = Path(check_rig.__file__).resolve().parent.parent
        self.assertEqual(check_rig.PHOTO_DIR, root / "frames")
        ignored = (root / ".gitignore").read_text().splitlines()
        self.assertIn("frames/", ignored)


class MainTest(unittest.TestCase):
    def test_file_mode_still_works(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frame.png"
            cv2.imwrite(str(path), warped_page())
            code, out = capture(main, ["check_rig.py", str(path)])
            blank = Path(d) / "blank.png"
            cv2.imwrite(str(blank), np.full((600, 800), 255, np.uint8))
            bad, bad_out = capture(main, ["check_rig.py", str(blank)])
        self.assertEqual(code, 0)
        self.assertIn("rho =", out)
        self.assertEqual(bad, 1)
        self.assertIn("FAIL", bad_out)

    def test_list_flag_needs_no_frame(self):
        orig = check_rig.list_cameras
        check_rig.list_cameras = lambda *a, **k: {}
        try:
            code, _ = capture(main, ["check_rig.py", "--list"])
        finally:
            check_rig.list_cameras = orig
        self.assertEqual(code, 0)

    def test_live_and_a_frame_together_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["check_rig.py", "--live", "frame.png"])


if __name__ == "__main__":
    unittest.main()
