"""A camera that drops out mid-session: LiveCamera reopens it, the window stays alive, and no check survives the gap."""
import threading
import time
import unittest

import numpy as np

from assemvio.camera import LiveCamera, RigError
from assemvio.mentor import CAMERA_LOST_SAID, Mentor, View, ViewGate
from assemvio.board import Board
from assemvio.plan import Plan
from assemvio.vision.mentor_view import run
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", BOARD)


class Cap:
    """Delivers `good` frames, then fails every read (an unplugged camera) or hangs until `unhang` is set."""

    def __init__(self, good=10 ** 6, level=0, hang=False):
        self.good, self.level, self.hang, self.unhang = good, level, hang, threading.Event()
        self.released, self.sets = threading.Event(), []

    def read(self):
        self.good -= 1
        if self.good >= 0:
            return True, np.full((4, 4, 3), self.level, np.uint8)
        if self.hang:
            self.unhang.wait(5)
        return False, None

    def set(self, prop, value):
        self.sets.append((prop, value))
        return True

    def get(self, prop):
        return 7.0

    def release(self):
        self.released.set()


def until(cond, max_s=5.0):
    end = time.monotonic() + max_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.002)
    return False


class LiveCameraTests(unittest.TestCase):
    def live(self, cap, reopen, **kw):
        cam = LiveCamera(cap, reopen, **dict(dict(read_timeout_s=0.2, retry_s=0.01, lost_wait_s=0.005), **kw))
        self.addCleanup(cam.release)
        return cam

    def test_an_unplugged_camera_is_released_reopened_and_delivers_again(self):
        old, new, tries = Cap(good=2, level=1), Cap(level=2), []

        def reopen():
            self.assertTrue(old.released.is_set())   # never held open twice
            tries.append(1)
            if len(tries) < 3:
                raise RigError("camera 1 did not open or delivered no frames")
            return new
        cam = self.live(old, reopen)
        self.assertEqual([cam.read()[0], cam.read()[0]], [True, True])
        self.assertFalse(cam.lost)
        self.assertEqual(cam.read(), (False, None))
        self.assertTrue(cam.lost)
        self.assertTrue(until(lambda: cam.read()[0]))
        self.assertFalse(cam.lost)
        self.assertEqual(int(cam.read()[1][0, 0, 0]), 2)
        self.assertEqual(len(tries), 3)

    def test_one_failed_read_is_not_a_lost_camera(self):
        class Hiccup(Cap):
            def read(self):
                ok = super().read()
                return (False, None) if self.good == 10 ** 6 - 2 else ok
        cam = self.live(Hiccup(), lambda: self.fail("reopened"))
        self.assertTrue(all(cam.read()[0] for _ in range(4)))
        self.assertFalse(cam.lost)

    def test_a_read_that_hangs_counts_as_lost_and_is_released_when_the_driver_lets_go(self):
        old = Cap(good=1, hang=True)
        cam = self.live(old, lambda: Cap(level=9))
        cam.read()
        t0 = time.monotonic()
        self.assertEqual(cam.read(), (False, None))
        self.assertLess(time.monotonic() - t0, 2)
        self.assertTrue(until(lambda: cam.read()[0]))   # a hung driver doesn't block the reopen
        self.assertFalse(old.released.is_set())
        old.unhang.set()
        self.assertTrue(old.released.wait(2))

    def test_any_error_while_reopening_is_retried(self):
        left = [OSError("driver"), RigError("busy")]

        def reopen():
            if left:
                raise left.pop()
            return Cap()
        cam = self.live(Cap(good=0), reopen)
        self.assertTrue(until(lambda: cam.read()[0]))

    def test_settings_go_to_the_camera_that_is_open_now(self):
        new = Cap()
        cam = self.live(Cap(good=0), lambda: new)
        cam.read()
        self.assertTrue(until(lambda: cam.read()[0]))
        self.assertTrue(cam.set(3, 4.0))
        self.assertEqual((new.sets, cam.get(3)), ([(3, 4.0)], 7.0))

    def test_settings_while_lost_are_refused_not_a_crash(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        cam = self.live(Cap(good=0), lambda: gate.wait(5) and Cap())
        cam.read()
        self.assertEqual((cam.set(3, 4.0), cam.get(3)), (False, 0.0))

    def test_quitting_mid_reopen_releases_a_camera_that_opens_late(self):
        gate, opening, late = threading.Event(), threading.Event(), Cap()

        def reopen():
            opening.set()
            gate.wait(5)
            return late
        cam = LiveCamera(Cap(good=0), reopen, retry_s=0.01, lost_wait_s=0.005)
        cam.read()
        self.assertTrue(opening.wait(2))
        cam.release()
        gate.set()
        self.assertTrue(late.released.wait(2))

    def test_release_releases_the_open_camera(self):
        cap = Cap()
        cam = LiveCamera(cap, lambda: self.fail("reopened"))
        cam.read()
        cam.release()
        self.assertTrue(cap.released.is_set())


class GateResetTests(unittest.TestCase):
    def test_time_with_no_camera_does_not_count_as_still(self):
        t = [0.0]
        gate = ViewGate(BOARD, clock=lambda: t[0])
        frame = np.zeros((40, 40, 3), np.uint8)
        gate.assess(frame)
        t[0] = 30.0
        gate.reset()
        self.assertTrue(gate.assess(frame).reason.startswith("settling (0.0"))


class LoopTests(unittest.TestCase):
    """The real loop, mentor and LiveCamera; only the camera, gate and keyboard are fake."""

    class Gate:
        def __init__(self, ready=True):
            self.ready, self.seen, self.resets = ready, 0, 0

        def assess(self, frame):
            self.seen += 1
            return View(self.ready, "clear" if self.ready else "hand in view")

        def reset(self):
            self.resets += 1

    def session(self, key, gate=None, good=3, reopen=None):
        self.said, self.checked = [], []
        self.mentor = Mentor(PLAN, perceive=lambda f: self.checked.append(f), speak=self.said.append)
        self.mentor.start()
        self.gate = gate or self.Gate()
        self.cam = LiveCamera(Cap(good=good), reopen or (lambda: Cap(level=5)), retry_s=0.01, lost_wait_s=0.005)
        self.addCleanup(self.cam.release)
        self.shown = []
        end = time.monotonic() + 5

        def k():
            return ord("q") if time.monotonic() > end else key()
        return run(self.cam, self.gate, self.mentor, show=self.shown.append, key=k, status=lambda: "")

    def test_the_session_survives_a_dropout_and_says_so_once(self):
        code = self.session(lambda: ord("q") if self.gate.resets and self.gate.seen > 5 else -1)
        self.assertEqual(code, 0)
        self.assertEqual(self.said.count(CAMERA_LOST_SAID), 1)
        self.assertEqual(sum(s.startswith("Camera is back") for s in self.said), 1)
        self.assertEqual(self.gate.resets, 1)
        self.assertEqual(self.mentor.step.id, PLAN.steps[0].id)

    def test_q_quits_while_the_camera_is_gone(self):
        hold = threading.Event()
        self.addCleanup(hold.set)
        code = self.session(lambda: ord("q") if self.cam.lost else -1, reopen=lambda: hold.wait(5) and Cap())
        self.assertEqual(code, 0)
        self.assertTrue(self.cam.lost)

    def test_a_check_waiting_when_the_camera_drops_never_fires_by_itself(self):
        # n pressed with a hand in view, then the camera drops; it comes back to a clear view.
        gate, pressed = self.Gate(ready=False), []

        def key():
            if not pressed:
                pressed.append(1)
                return ord("n")
            if gate.resets:
                gate.ready = True
            return ord("q") if gate.resets and gate.seen > 10 else -1
        self.session(key, gate=gate)
        self.assertEqual(self.checked, [])
        self.assertIn("Camera is back. Press n to check.", self.said)

    def test_n_while_the_camera_is_gone_checks_nothing(self):
        hold, pressed = threading.Event(), []

        def key():
            if self.cam.lost and len(pressed) < 3:
                pressed.append(1)
                return ord("n")
            if self.cam.lost:
                hold.set()
            return ord("q") if self.gate.resets and self.gate.seen > 8 else -1
        self.session(key, reopen=lambda: hold.wait(5) and Cap(level=5))
        self.assertEqual((len(pressed), self.checked), (3, []))


if __name__ == "__main__":
    unittest.main()
