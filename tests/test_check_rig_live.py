"""check_rig live mode: camera open/list, per-frame report, overlay, the keyboard loop. No hardware: fakes."""
import contextlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board
from scripts import check_rig
from assemvio import camera
from assemvio.vision import rig
from assemvio.camera import RigError, list_cameras, open_camera
from scripts.check_rig import main
from assemvio.vision.rig import render_overlay, rig_report, rig_rho, run_live
from assemvio.vision.paper_board import board_dict
from tests.test_check_rig import board_px, warped_page


class FakeCap:
    """Stands in for cv2.VideoCapture: delivers `frames` in turn (the last one repeats)."""
    def __init__(self, frames, opened=True, fourcc="MJPG"):
        self.frames, self.opened, self.sets, self.released, self.n = frames, opened, {}, False, 0
        self.order, self.fourcc = [], fourcc     # order: props in the sequence they were set

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.sets[prop] = value
        self.order.append(prop)
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FOURCC:
            return float(int.from_bytes(self.fourcc.encode(), "little"))
        return 0.0

    def read(self):
        f = self.frames[min(self.n, len(self.frames) - 1)]
        self.n += 1
        return True, f

    def release(self):
        self.released = True


def setUpModule():
    # open_camera applies config/camera.json; keep a real one on this machine out of the fake-camera tests
    # (open_camera reads camera.CAMERA_CONFIG; main() reads check_rig's own import of it)
    global _orig_config
    _orig_config = camera.CAMERA_CONFIG, check_rig.CAMERA_CONFIG
    camera.CAMERA_CONFIG = check_rig.CAMERA_CONFIG = Path("no-such-dir") / "camera.json"


def tearDownModule():
    camera.CAMERA_CONFIG, check_rig.CAMERA_CONFIG = _orig_config


def own_w(img):
    """Baseline = this image's own edge width, so rho_eff == rho: for tests about the rho threshold itself."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return rig.edge_width(g, rig._find_markers(g))[0]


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
    def test_requests_1080p_by_default_never_4k(self):
        cap = FakeCap([frame_of(1920, 1080)])
        got, out = capture(open_camera, 1, lambda i, b: cap)
        self.assertEqual((cap.sets[cv2.CAP_PROP_FRAME_WIDTH], cap.sets[cv2.CAP_PROP_FRAME_HEIGHT]), (1920, 1080))
        self.assertIn("1920x1080", out)

    def test_requests_exactly_the_size_given_and_prints_the_delivered_size(self):
        cap, calls = FakeCap([frame_of(3840, 2160)]), []
        got, out = capture(open_camera, 1, lambda i, backend: calls.append((i, backend)) or cap, **{"size": (3840, 2160)})
        self.assertIs(got, cap)
        self.assertEqual(calls, [(1, cv2.CAP_DSHOW)])
        self.assertEqual((cap.sets[cv2.CAP_PROP_FRAME_WIDTH], cap.sets[cv2.CAP_PROP_FRAME_HEIGHT]), (3840, 2160))
        self.assertIn("3840x2160", out)

    def test_fourcc_mjpg_is_set_before_and_again_after_width_and_height(self):
        cap = FakeCap([frame_of(3840, 2160)])
        capture(open_camera, 0, lambda i, b: cap)
        self.assertEqual(cap.order, [cv2.CAP_PROP_FOURCC, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                     cv2.CAP_PROP_FOURCC])
        self.assertEqual(cap.sets[cv2.CAP_PROP_FOURCC], cv2.VideoWriter_fourcc(*"MJPG"))

    def test_a_driver_that_drops_mjpg_when_the_size_changes_still_ends_up_on_mjpg(self):
        """The J1702C webcam (Dec 29): setting the size put it back on YUY2, which is 5 fps at 1080p, not 30."""
        class DropsFormat(FakeCap):
            def set(self, prop, value):
                if prop == cv2.CAP_PROP_FOURCC:
                    self.fourcc = int(value).to_bytes(4, "little").decode()
                elif prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                    self.fourcc = "YUY2"
                return super().set(prop, value)

        _, out = capture(open_camera, 1, lambda i, b: DropsFormat([frame_of(1920, 1080)], fourcc="YUY2"))
        self.assertIn("1920x1080 MJPG", out)

    def test_prints_the_delivered_fourcc_and_backend(self):
        _, out = capture(open_camera, 0, lambda i, b: FakeCap([frame_of(3840, 2160)], fourcc="MJPG"))
        self.assertIn("MJPG", out)
        self.assertIn("DSHOW", out)

    def test_dshow_stuck_at_1080p_retries_with_msmf_and_reports_which_backend_won(self):
        calls, caps = [], {cv2.CAP_DSHOW: FakeCap([frame_of(1920, 1080)]),
                           cv2.CAP_MSMF: FakeCap([frame_of(3840, 2160)])}

        def factory(i, backend):
            calls.append((i, backend))
            return caps[backend]

        cap, out = capture(open_camera, 2, factory, size=(3840, 2160))
        self.assertEqual(calls, [(2, cv2.CAP_DSHOW), (2, cv2.CAP_MSMF)])
        self.assertIs(cap, caps[cv2.CAP_MSMF])
        self.assertTrue(caps[cv2.CAP_DSHOW].released)
        self.assertFalse(caps[cv2.CAP_MSMF].released)
        self.assertIn("1920x1080", out)               # what DSHOW gave is still reported
        self.assertRegex(out, r"3840x2160.*MSMF")
        self.assertEqual(caps[cv2.CAP_MSMF].order[0], cv2.CAP_PROP_FOURCC)   # same negotiation on MSMF

    def test_anything_but_2160_rows_on_both_backends_fails_loudly_and_releases(self):
        caps = [FakeCap([frame_of(1920, 1080)]), FakeCap([frame_of(1280, 720)])]
        it = iter(caps)
        with self.assertRaisesRegex(RigError, "DSHOW 1920x1080.*MSMF 1280x720.*2160"):
            capture(open_camera, 0, lambda i, b: next(it), min_rows=2160, size=(3840, 2160))
        self.assertTrue(all(c.released for c in caps))

    def test_1080p_is_accepted_by_default_and_prints_the_size_without_a_warning(self):
        _, out = capture(open_camera, 0, lambda i, b: FakeCap([frame_of(1920, 1080)]))
        self.assertIn("1920x1080", out)
        self.assertNotIn("WARNING", out)

    def test_both_backends_giving_1080p_keeps_the_capture_open(self):
        made = []

        def factory(i, b):
            made.append(FakeCap([frame_of(1920, 1080)]))
            return made[-1]

        cap, out = capture(open_camera, 0, factory, min_rows=1080, size=(3840, 2160))
        self.assertIs(cap, made[-1])
        self.assertFalse(cap.released)
        self.assertIn("1920x1080", out)

    def test_min_rows_keeps_the_better_backend_when_neither_reaches_2160(self):
        made = []

        def factory(i, backend):
            rows = 1080 if backend == cv2.CAP_DSHOW else 720
            made.append((backend, FakeCap([frame_of(rows * 16 // 9, rows)])))
            return made[-1][1]

        cap, out = capture(open_camera, 0, factory, min_rows=1080, size=(3840, 2160))
        self.assertEqual([b for b, _ in made], [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_DSHOW])   # reopened DSHOW
        self.assertIs(cap, made[-1][1])
        self.assertTrue(made[0][1].released and made[1][1].released)
        self.assertIn("1920x1080", out)

    def test_below_min_rows_still_fails_even_when_min_rows_is_lowered(self):
        with self.assertRaisesRegex(RigError, "need 1080 rows"):
            capture(open_camera, 0, lambda i, b: FakeCap([frame_of(1280, 720)]), min_rows=1080)

    def test_camera_that_will_not_open_fails(self):
        with self.assertRaisesRegex(RigError, "camera 3"):
            capture(open_camera, 3, lambda i, b: FakeCap([], opened=False))


class HangingCap(FakeCap):
    """A camera whose read() blocks until `gate` is set, like a driver that never answers."""
    def __init__(self, gate):
        super().__init__([frame_of(3840, 2160)])
        self.gate = gate

    def read(self):
        self.gate.wait(10)
        return super().read()


class TimeoutTest(unittest.TestCase):
    def setUp(self):
        self.gate = threading.Event()
        self.orig = camera.OPEN_TIMEOUT_S
        camera.OPEN_TIMEOUT_S = 0.2
        self.addCleanup(self.gate.set)
        self.addCleanup(setattr, check_rig, "OPEN_TIMEOUT_S", self.orig)

    def test_hanging_read_times_out_on_each_backend_and_says_which(self):
        caps = []

        def factory(i, b):
            caps.append(HangingCap(self.gate))
            return caps[-1]

        _, out = capture(self._swallow, open_camera, 2, factory)
        self.assertIn("camera 2: timed out via DSHOW", out)
        self.assertIn("camera 2: timed out via MSMF", out)

    def test_timeout_retries_the_backend_once_without_fourcc(self):
        caps = [HangingCap(self.gate), FakeCap([frame_of(1920, 1080)])]
        it = iter(caps)
        got, out = capture(open_camera, 1, lambda i, b: next(it))
        self.assertIs(got, caps[1])
        self.assertNotIn(cv2.CAP_PROP_FOURCC, caps[1].order)
        self.assertEqual(caps[1].order, [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        self.assertIn("camera 1: timed out via DSHOW", out)
        self.assertIn("without setting FOURCC", out)
        self.assertIn("1920x1080", out)

    def test_hanging_factory_times_out_too(self):
        def factory(i, b):
            self.gate.wait(10)
            return FakeCap([frame_of(3840, 2160)])

        _, out = capture(self._swallow, open_camera, 0, factory)
        self.assertIn("camera 0: timed out via DSHOW", out)

    def test_timed_out_capture_is_released(self):
        cap = HangingCap(self.gate)
        capture(self._swallow, open_camera, 0, lambda i, b: cap)
        self.gate.set()
        for _ in range(50):
            if cap.released:
                break
            time.sleep(0.02)
        self.assertTrue(cap.released)

    def test_list_moves_on_to_the_next_camera(self):
        def factory(i, b):
            return HangingCap(self.gate) if i == 0 else FakeCap([frame_of(3840, 2160)])

        result, out = capture(list_cameras, factory, range(2), size=(3840, 2160))
        self.assertIsNone(result[0])
        self.assertEqual(result[1]["size"], (3840, 2160))
        self.assertIn("camera 0: timed out via DSHOW", out)

    @staticmethod
    def _swallow(fn, *a):
        try:
            fn(*a)
        except RigError:
            pass


class ListCamerasTest(unittest.TestCase):
    def test_tries_indices_0_to_4_and_prints_each_delivered_size(self):
        caps = {0: FakeCap([frame_of(1280, 720)]), 2: FakeCap([frame_of(3840, 2160)])}
        tried = []

        def factory(i, backend):
            tried.append(i)
            return caps.get(i, FakeCap([], opened=False))

        result, out = capture(list_cameras, factory, size=(3840, 2160))
        self.assertEqual(tried[:3], [0, 0, 1])        # camera 0 is retried on MSMF (stuck at 720p), then 1
        self.assertEqual(sorted(set(tried)), [0, 1, 2, 3, 4])
        self.assertEqual(result[2], {"size": (3840, 2160), "fourcc": "MJPG", "backend": "DSHOW"})
        self.assertEqual(result[0]["size"], (1280, 720))
        self.assertIsNone(result[1])
        self.assertIn("camera 2: 3840x2160 MJPG via DSHOW", out)
        self.assertIn("camera 0: 1280x720", out)
        self.assertIn("camera 1: not available", out)
        self.assertTrue(all(c.released for c in caps.values()))

    def test_list_requests_4k_mjpg_in_order_and_retries_a_1080p_index_on_msmf(self):
        caps = {cv2.CAP_DSHOW: FakeCap([frame_of(1920, 1080)], fourcc="YUY2"),
                cv2.CAP_MSMF: FakeCap([frame_of(3840, 2160)], fourcc="MJPG")}
        result, out = capture(list_cameras, lambda i, b: caps[b] if i == 0 else FakeCap([], opened=False),
                              size=(3840, 2160))
        self.assertEqual(caps[cv2.CAP_DSHOW].order, [cv2.CAP_PROP_FOURCC, cv2.CAP_PROP_FRAME_WIDTH,
                                                     cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FOURCC])
        self.assertEqual(caps[cv2.CAP_DSHOW].sets[cv2.CAP_PROP_FRAME_HEIGHT], 2160)
        self.assertEqual(result[0], {"size": (3840, 2160), "fourcc": "MJPG", "backend": "MSMF"})
        self.assertIn("1920x1080 YUY2 via DSHOW", out)   # DSHOW's answer is still shown
        self.assertIn("camera 0: 3840x2160 MJPG via MSMF", out)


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
                                stamp=lambda: "20261028-120000", baseline_w=own_w(frame))
            names = sorted(p.name for p in Path(d).iterdir())
            raw = cv2.imread(str(Path(d) / "20261028-120000.png"))
        self.assertEqual(code, 0)
        self.assertEqual(names, ["20261028-120000.png", "20261028-120000_overlay.png"])
        self.assertTrue(np.array_equal(raw, frame))      # the raw frame is saved untouched
        self.assertTrue(shown)
        self.assertIn("rho", out)

    def test_shown_image_fits_the_screen_but_the_saved_overlay_is_full_size(self):
        frame = bgr(warped_page())
        keys, shown, t = iter([ord("s"), ord("q")]), [], iter(range(0, 100))
        with tempfile.TemporaryDirectory() as d:
            capture(run_live, FakeCap([frame]), Board.from_dict(board_dict()),
                    show=lambda img: shown.append(img), key=lambda: next(keys), clock=lambda: float(next(t)),
                    out_dir=Path(d), stamp=lambda: "x", baseline_w=own_w(frame), screen=(800, 600))
            saved = cv2.imread(str(Path(d) / "x_overlay.png"))
        h, w = shown[0].shape[:2]
        mw, mh = 800 * rig.SCREEN_FILL, 600 * rig.SCREEN_FILL
        self.assertTrue(w <= mw + 0.5 and h <= mh + 0.5, (w, h))
        self.assertTrue(abs(w - mw) <= 1 or abs(h - mh) <= 1, (w, h))   # as big as fits, not smaller
        self.assertGreater(saved.shape[1], 800)
        self.assertAlmostEqual(w / h, saved.shape[1] / saved.shape[0], delta=0.02)

    def test_report_is_refreshed_once_per_second_not_every_frame(self):
        frame = bgr(warped_page())
        calls, keys = [], iter([0, 0, 0, 0, 0, ord("q")])
        real = rig.rig_report
        rig.rig_report = lambda img, board, **k: calls.append(1) or real(img, board, **k)
        try:
            ticks = iter([0.0, 0.2, 0.4, 0.6, 1.1, 1.2, 1.3])   # reports at t=0 and t=1.1 only
            capture(run_live, FakeCap([frame]), Board.from_dict(board_dict()), show=lambda i: None,
                    key=lambda: next(keys), clock=lambda: next(ticks), out_dir=Path("."), stamp=lambda: "x")
        finally:
            rig.rig_report = real
        self.assertEqual(len(calls), 2)


class FitToScreenTest(unittest.TestCase):
    def test_a_wide_overlay_is_shrunk_to_fit_keeping_its_aspect(self):
        out = rig.fit_to_screen(frame_of(3700, 1118), (1920, 1080))
        want_w = 1920 * rig.SCREEN_FILL                    # width is the tight side
        self.assertAlmostEqual(out.shape[1], want_w, delta=1)
        self.assertAlmostEqual(out.shape[0], 1118 * want_w / 3700, delta=1)

    def test_a_small_image_is_never_enlarged(self):
        img = frame_of(640, 480)
        self.assertIs(rig.fit_to_screen(img, (1728, 972)), img)

    def test_screen_size_is_positive_with_a_fallback(self):
        w, h = rig.screen_size()
        self.assertTrue(w > 0 and h > 0)


class SaveLocationTest(unittest.TestCase):
    def test_default_save_dir_is_the_gitignored_frames_folder_not_test_photos(self):
        root = Path(check_rig.__file__).resolve().parent.parent
        self.assertEqual(rig.PHOTO_DIR, root / "frames")
        ignored = (root / ".gitignore").read_text().splitlines()
        self.assertIn("frames/", ignored)


class RhoGateTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.from_dict(board_dict())

    def test_min_rho_eff_defaults_to_3_3(self):
        self.assertEqual(check_rig.MIN_RHO_EFF, 3.3)
        self.assertFalse(hasattr(check_rig, "MIN_RHO"))   # no second gate on raw rho

    def test_file_mode_fails_below_min_rho_eff_and_says_so(self):
        small = cv2.resize(warped_page(), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "small.png"
            cv2.imwrite(str(path), small)
            code, out = capture(main, ["check_rig.py", str(path), "--baseline-w", str(own_w(small))])
        self.assertEqual(code, 1)
        self.assertRegex(out, r"rho = \d\.\d+ px/mm")
        self.assertIn("FAIL", out)
        self.assertIn("rho_eff >= 3.3)", out)     # the half-size page has rho_eff 2.67

    def test_min_rho_eff_flag_moves_the_threshold_in_file_mode(self):
        # the page has rho_eff 5.34 against its own baseline
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ok.png"
            cv2.imwrite(str(path), warped_page())
            base = ["check_rig.py", str(path), "--baseline-w", str(own_w(warped_page()))]
            hi, hi_out = capture(main, base + ["--min-rho-eff", "6"])
            lo, _ = capture(main, base + ["--min-rho-eff", "5"])
        self.assertEqual((hi, lo), (1, 0))
        self.assertIn("rho_eff >= 6", hi_out)

    def test_min_rho_eff_flag_reaches_run_live(self):
        seen = []
        orig = (check_rig.open_camera, check_rig.run_live, check_rig.Board.load)
        check_rig.open_camera = lambda idx, factory=None, min_rows=None, size=None: FakeCap([])
        check_rig.run_live = lambda cap, board, **k: seen.append(k["min_rho_eff"]) or 0
        check_rig.Board.load = classmethod(lambda cls, p: Board.from_dict(board_dict()))
        try:
            capture(main, ["check_rig.py", "--live"])
            capture(main, ["check_rig.py", "--live", "--min-rho-eff", "3.5"])
        finally:
            check_rig.open_camera, check_rig.run_live, check_rig.Board.load = orig
        self.assertEqual(seen, [3.3, 3.5])

    def test_run_live_exit_code_uses_the_given_threshold(self):
        frame = bgr(warped_page())
        code, out = capture(run_live, FakeCap([frame]), self.board, show=lambda i: None, key=lambda: ord("q"),
                            clock=lambda: 0.0, out_dir=Path("."), stamp=lambda: "x", baseline_w=own_w(frame),
                            min_rho_eff=6.0)
        self.assertEqual(code, 1)
        self.assertIn("need 6", out)

    def test_file_mode_passes_at_or_above_min_rho(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ok.png"
            cv2.imwrite(str(path), warped_page())
            code, out = capture(main, ["check_rig.py", str(path), "--baseline-w", str(own_w(warped_page()))])
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)

    def test_live_summary_and_exit_code_follow_the_last_report(self):
        good = bgr(warped_page())
        small = bgr(cv2.resize(warped_page(), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        for frame, want_code, word in ((good, 0, "PASS"), (small, 1, "FAIL")):
            code, out = capture(run_live, FakeCap([frame]), self.board, show=lambda i: None,
                                key=lambda: ord("q"), clock=lambda: 0.0, out_dir=Path("."), stamp=lambda: "x",
                                baseline_w=own_w(frame))
            self.assertEqual(code, want_code)
            self.assertIn(word, out)


class MainTest(unittest.TestCase):
    def test_file_mode_still_works(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frame.png"
            cv2.imwrite(str(path), warped_page())
            code, out = capture(main, ["check_rig.py", str(path), "--baseline-w", str(own_w(warped_page()))])
            blank = Path(d) / "blank.png"
            cv2.imwrite(str(blank), np.full((600, 800), 255, np.uint8))
            bad, bad_out = capture(main, ["check_rig.py", str(blank)])
        self.assertEqual(code, 0)
        self.assertIn("rho =", out)
        self.assertEqual(bad, 1)
        self.assertIn("FAIL", bad_out)

    def test_min_rows_defaults_to_1080_and_is_passed_to_open_camera(self):
        seen = []
        orig = (check_rig.open_camera, check_rig.run_live, check_rig.Board.load)
        check_rig.open_camera = lambda idx, factory=None, min_rows=None, size=None: seen.append((idx, min_rows, size)) or FakeCap([])
        check_rig.run_live = lambda cap, board, **k: 0
        check_rig.Board.load = classmethod(lambda cls, p: Board.from_dict(board_dict()))
        try:
            capture(main, ["check_rig.py", "--live"])
            capture(main, ["check_rig.py", "--live", "--cam", "2", "--min-rows", "720", "--size", "1280x720"])
        finally:
            check_rig.open_camera, check_rig.run_live, check_rig.Board.load = orig
        self.assertEqual(seen, [(0, 1080, (1920, 1080)), (2, 720, (1280, 720))])

    def test_zoom_flag_is_set_after_open_and_read_back(self):
        from tests.test_camera_settings import ZoomCap
        cap = ZoomCap(100, 500, 100)
        orig = (check_rig.open_camera, check_rig.run_live, check_rig.Board.load)
        check_rig.open_camera = lambda idx, factory=None, min_rows=None, size=None: cap
        check_rig.run_live = lambda c, board, **k: 0
        check_rig.Board.load = classmethod(lambda cls, p: Board.from_dict(board_dict()))
        try:
            _, out = capture(main, ["check_rig.py", "--live", "--cam", "1", "--zoom", "300"])
            _, out2 = capture(main, ["check_rig.py", "--live", "--cam", "1", "--zoom", "900"])
        finally:
            check_rig.open_camera, check_rig.run_live, check_rig.Board.load = orig
        self.assertRegex(out, r"zoom.*300")
        self.assertRegex(out2, r"WARNING.*zoom.*900")

    def test_bad_size_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["check_rig.py", "--live", "--size", "big"])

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
