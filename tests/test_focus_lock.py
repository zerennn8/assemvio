"""Focus lock: an autofocus webcam must not hunt when a hand comes in. The fake follows OpenCV's DSHOW code:
AUTOFOCUS reads back a flag (1 auto, 2 manual, -1 no focus control) and only a set of 1 turns it on."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2

from assemvio.camera import lock_focus, open_camera, save
from scripts import camera_settings
from tests.test_check_rig_live import capture
from tests.test_camera_settings import PropsCap

AF, FOCUS, ZOOM = cv2.CAP_PROP_AUTOFOCUS, cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_ZOOM


class Clock:
    """Moves on 0.5 s per look, so a settle wait ends without real time passing."""
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.5
        return self.t


class FocusCap(PropsCap):
    """Autofocus lens: while auto is on, every frame read moves the lens to `sharp`."""
    def __init__(self, sharp=40.0, has_focus=True, sticky_auto=False):
        super().__init__({"zoom": 100.0})
        self.sharp, self.has_focus, self.sticky_auto = sharp, has_focus, sticky_auto
        self.values.update({AF: 1.0, FOCUS: 0.0} if has_focus else {AF: -1.0, FOCUS: -1.0})

    def set(self, prop, value):
        if prop in (AF, FOCUS):
            self.order.append(prop)
            if not self.has_focus:
                return False
            if prop == AF:
                value = 1.0 if value == 1 or self.sticky_auto else 2.0
            self.values[prop] = float(value)
            return True
        return super().set(prop, value)

    def read(self):
        if self.values[AF] == 1.0:
            self.values[FOCUS] = self.sharp
        return super().read()


def saved(cap, path, **kw):
    _, out = capture(save, factory=lambda i, b: cap, path=path, clock=Clock(), **kw)
    return json.loads(path.read_text()), out


class FocusLockTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "camera.json"

    def test_lock_lets_autofocus_settle_then_holds_that_distance(self):
        cap = FocusCap(sharp=40.0)
        got, _ = capture(lock_focus, cap, clock=Clock())
        self.assertEqual(got, 40.0)
        self.assertEqual((cap.values[AF], cap.values[FOCUS]), (2.0, 40.0))

    def test_saved_lock_is_applied_on_open_without_warnings(self):
        data, _ = saved(FocusCap(sharp=40.0), self.path, zoom=100, focus_lock=True)
        self.assertEqual(data["focus"], 40.0)
        fresh = FocusCap(sharp=99.0)                      # replugged: autofocus is on again
        _, out = capture(open_camera, 1, lambda i, b: fresh, settings_path=self.path)
        fresh.read()
        self.assertEqual((fresh.values[AF], fresh.values[FOCUS]), (2.0, 40.0))
        self.assertNotIn("WARNING", out)

    def test_zoom_is_set_before_the_focus_is_measured(self):
        cap = FocusCap()
        saved(cap, self.path, zoom=100, focus_lock=True)
        self.assertLess(cap.order.index(ZOOM), cap.order.index(AF))

    def test_fixed_focus_camera_has_nothing_to_lock(self):
        data, out = saved(FocusCap(has_focus=False), self.path, focus_lock=True)
        self.assertNotIn("focus", data)
        self.assertRegex(out, "no focus control")

    def test_a_driver_that_keeps_autofocus_on_is_not_saved_as_locked(self):
        data, out = saved(FocusCap(sticky_auto=True), self.path, focus_lock=True)
        self.assertNotIn("focus", data)
        self.assertRegex(out, "WARNING.*autofocus")

    def test_save_without_the_flag_leaves_focus_alone_and_says_an_old_lock_is_gone(self):
        self.path.write_text(json.dumps({"props": {}, "focus": 40.0}))
        cap = FocusCap()
        data, out = saved(cap, self.path)
        self.assertNotIn("focus", data)
        self.assertNotIn(AF, cap.order)
        self.assertRegex(out, "--lock-focus")

    def test_cli_flag(self):
        seen, orig = [], camera_settings.save
        camera_settings.save = lambda **k: seen.append(k)
        try:
            camera_settings.main(["camera_settings.py", "save", "--lock-focus"])
            camera_settings.main(["camera_settings.py", "save"])
        finally:
            camera_settings.save = orig
        self.assertEqual([k["focus_lock"] for k in seen], [True, False])


if __name__ == "__main__":
    unittest.main()
