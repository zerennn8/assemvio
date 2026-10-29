"""camera_settings: save the UVC properties to config/camera.json, apply them (with read-back) on every open."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2

from scripts import camera_settings
from scripts.camera_settings import PROPS, apply_settings, probe_zoom, read_settings, save, set_zoom, zoom_range
from scripts.check_rig import open_camera
from tests.test_check_rig_live import FakeCap, capture, frame_of

REAL = {"auto_exposure": 0.25, "exposure": -6.0, "auto_wb": 0.0, "wb_temperature": 4600.0, "brightness": 128.0,
        "contrast": 32.0, "saturation": 64.0, "sharpness": 3.0, "zoom": 150.0, "pan": 0.0, "tilt": 0.0}


class PropsCap(FakeCap):
    """FakeCap with real property memory. `refuse` names props the driver silently ignores on set."""
    def __init__(self, values=None, refuse=()):
        super().__init__([frame_of(1920, 1080)])
        self.values = {PROPS[k]: v for k, v in (values or {}).items()}
        self.refuse = {PROPS[k] for k in refuse}

    def set(self, prop, value):
        super().set(prop, value)
        if prop not in self.refuse:
            self.values[prop] = value
        return True

    def get(self, prop):
        return self.values[prop] if prop in self.values else super().get(prop)


class SaveTest(unittest.TestCase):
    def test_props_cover_the_requested_controls(self):
        self.assertEqual(set(PROPS), set(REAL))

    def test_save_opens_cam_1_dshow_1080p_and_writes_every_prop(self):
        cap, calls = PropsCap(REAL), []
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            capture(save, factory=lambda i, b: calls.append((i, b)) or cap, path=path)
            data = json.loads(path.read_text())
        self.assertEqual(calls[0], (1, cv2.CAP_DSHOW))
        self.assertEqual(data["props"], {k: v for k, v in REAL.items() if k != "zoom"})   # zoom only via --zoom
        self.assertNotIn("zoom_explicit", data)
        self.assertEqual(data["size"], [1920, 1080])
        self.assertTrue(cap.released)

    def test_save_reads_the_camera_as_it_is_without_applying_an_old_config(self):
        cap = PropsCap(REAL)
        with tempfile.TemporaryDirectory() as d:
            capture(save, factory=lambda i, b: cap, path=Path(d) / "camera.json")
        self.assertEqual(cap.order, [cv2.CAP_PROP_FOURCC, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])

    def test_save_with_zoom_sets_it_reads_it_back_and_marks_it_explicit(self):
        cap = ZoomCap(lo=100, hi=500, now=100)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            capture(save, factory=lambda i, b: cap, path=path, zoom=300)
            data = json.loads(path.read_text())
        self.assertEqual(cap.values[PROPS["zoom"]], 300)
        self.assertEqual(data["props"]["zoom"], 300)
        self.assertTrue(data["zoom_explicit"])

    def test_read_settings_returns_floats_by_name(self):
        self.assertEqual(read_settings(PropsCap(REAL)), REAL)


class ApplyTest(unittest.TestCase):
    def test_auto_flags_are_set_before_the_manual_values(self):
        cap = PropsCap()
        capture(apply_settings, cap, REAL)
        self.assertEqual(cap.order[:2], [PROPS["auto_exposure"], PROPS["auto_wb"]])
        self.assertEqual(sorted(cap.order), sorted(PROPS.values()))

    def test_values_are_read_back_and_zoom_is_printed(self):
        cap = PropsCap()
        bad, out = capture(apply_settings, cap, REAL)
        self.assertEqual(bad, [])
        self.assertNotIn("WARNING", out)
        self.assertRegex(out, r"zoom\D*150")

    def test_a_value_the_driver_ignores_warns_with_both_numbers(self):
        cap = PropsCap({"exposure": -3.0}, refuse=["exposure"])
        bad, out = capture(apply_settings, cap, REAL)
        self.assertEqual(bad, ["exposure"])
        self.assertRegex(out, r"WARNING.*exposure.*-6.*-3")

    def test_unsaved_props_are_left_alone(self):
        cap = PropsCap()
        capture(apply_settings, cap, {"zoom": 120.0})
        self.assertEqual(cap.order, [PROPS["zoom"]])


class OpenCameraAppliesConfigTest(unittest.TestCase):
    def test_open_camera_applies_the_config_and_prints_zoom(self):
        cap = PropsCap()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text(json.dumps({"props": REAL, "zoom_explicit": True}))
            got, out = capture(open_camera, 1, lambda i, b: cap, settings_path=path)
        self.assertIs(got, cap)
        self.assertEqual(cap.values[PROPS["zoom"]], 150.0)
        self.assertRegex(out, r"zoom\D*150")

    def test_open_camera_warns_on_mismatch_but_still_opens(self):
        cap = PropsCap(refuse=["zoom"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text(json.dumps({"props": REAL, "zoom_explicit": True}))
            got, out = capture(open_camera, 1, lambda i, b: cap, settings_path=path)
        self.assertIs(got, cap)
        self.assertRegex(out, r"WARNING.*zoom")

    def test_a_zoom_saved_without_the_flag_is_not_applied(self):
        cap = PropsCap({"zoom": 300.0})                    # zoomed in by hand; the old file says 100
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text(json.dumps({"props": dict(REAL, zoom=100.0)}))
            _, out = capture(open_camera, 1, lambda i, b: cap, settings_path=path)
        self.assertEqual(cap.values[PROPS["zoom"]], 300.0)
        self.assertNotIn(PROPS["zoom"], cap.order)
        self.assertEqual(cap.values[PROPS["exposure"]], -6.0)   # the rest still applied
        self.assertRegex(out, r"zoom.*not applied.*300")

    def test_no_config_file_is_said_once_and_not_an_error(self):
        cap = PropsCap()
        got, out = capture(open_camera, 1, lambda i, b: cap, settings_path=Path("nope") / "camera.json")
        self.assertIs(got, cap)
        self.assertIn("no camera settings", out)

    def test_settings_path_none_skips_it_silently(self):
        _, out = capture(open_camera, 1, lambda i, b: PropsCap(), settings_path=None)
        self.assertNotIn("camera settings", out)


class ZoomCap(PropsCap):
    """Like the real camera 1 on DSHOW: zoom outside [lo, hi] is rejected (set -> False, value unchanged)."""
    def __init__(self, lo, hi, now):
        super().__init__({"zoom": float(now)})
        self.lo, self.hi = lo, hi

    def set(self, prop, value):
        if prop == PROPS["zoom"] and not self.lo <= value <= self.hi:
            self.order.append(prop)
            return False
        return super().set(prop, value)


class ZoomTest(unittest.TestCase):
    def test_set_zoom_reads_back(self):
        cap = ZoomCap(100, 500, 100)
        got, out = capture(set_zoom, cap, 250)
        self.assertEqual(got, 250)
        self.assertNotIn("WARNING", out)
        self.assertRegex(out, r"zoom.*250")

    def test_set_zoom_warns_when_the_driver_rejects_it(self):
        cap = ZoomCap(100, 500, 100)
        got, out = capture(set_zoom, cap, 800)
        self.assertEqual(got, 100)
        self.assertRegex(out, r"WARNING.*zoom.*800.*100")

    def test_range_is_found_from_what_the_driver_accepts_and_zoom_is_restored(self):
        cap = ZoomCap(100, 500, 230)
        rng, _ = capture(zoom_range, cap)
        self.assertEqual(rng, (100, 500))
        self.assertEqual(cap.values[PROPS["zoom"]], 230)

    def test_probe_tries_min_middle_max_and_reports_rho_for_each(self):
        cap, seen = ZoomCap(100, 500, 230), []

        def rho_of(frame):
            seen.append(cap.values[PROPS["zoom"]])
            return cap.values[PROPS["zoom"]] / 100        # stand-in: rho grows with zoom
        rows, out = capture(probe_zoom, cap, rho_of, settle_frames=2)
        self.assertEqual([(r["asked"], r["read"], r["rho"]) for r in rows],
                         [(100, 100, 1.0), (300, 300, 3.0), (500, 500, 5.0)])
        self.assertEqual(seen, [100, 300, 500])
        self.assertEqual(cap.values[PROPS["zoom"]], 230)   # left as found
        self.assertIn("100", out)
        self.assertIn("500", out)
        self.assertRegex(out, r"range 100.*500")

    def test_probe_survives_no_rho(self):
        cap = ZoomCap(100, 500, 100)
        rows, out = capture(probe_zoom, cap, lambda f: None, settle_frames=1)
        self.assertEqual([r["rho"] for r in rows], [None] * 3)
        self.assertIn("n/a", out)


class CliTest(unittest.TestCase):
    def test_save_subcommand_passes_cam_and_size(self):
        seen, orig = [], camera_settings.save
        camera_settings.save = lambda **k: seen.append(k)
        try:
            camera_settings.main(["camera_settings.py", "save", "--cam", "2", "--size", "1280x720"])
        finally:
            camera_settings.save = orig
        self.assertEqual((seen[0]["index"], seen[0]["size"]), (2, (1280, 720)))

    def test_cam_defaults_to_1_and_1080p(self):
        seen, orig = [], camera_settings.save
        camera_settings.save = lambda **k: seen.append(k)
        try:
            camera_settings.main(["camera_settings.py", "save"])
        finally:
            camera_settings.save = orig
        self.assertEqual((seen[0]["index"], seen[0]["size"], seen[0]["zoom"]), (1, (1920, 1080), None))

    def test_save_zoom_flag(self):
        seen, orig = [], camera_settings.save
        camera_settings.save = lambda **k: seen.append(k)
        try:
            camera_settings.main(["camera_settings.py", "save", "--zoom", "300"])
        finally:
            camera_settings.save = orig
        self.assertEqual(seen[0]["zoom"], 300)


if __name__ == "__main__":
    unittest.main()
