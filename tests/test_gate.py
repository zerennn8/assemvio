import unittest

import numpy as np

from knowforge.gate import ChangeGate


def gray(v):
    return np.full((20, 20), v, np.uint8)


class GateTest(unittest.TestCase):
    def test_first_frame_passes_and_still_frames_do_not(self):
        g = ChangeGate(tau=4.0)
        self.assertTrue(g.changed(gray(100)))
        self.assertFalse(g.changed(gray(100)))

    def test_big_change_passes(self):
        g = ChangeGate(tau=4.0)
        g.changed(gray(100))
        self.assertTrue(g.changed(gray(120)))

    def test_slow_drift_adds_up(self):
        # Each frame moves by 2 (< tau), but the reference is the last *sent* frame, so +6 trips it.
        g = ChangeGate(tau=4.0)
        g.changed(gray(100))
        self.assertEqual([g.changed(gray(100 + 2 * i)) for i in (1, 2, 3)], [False, False, True])


if __name__ == "__main__":
    unittest.main()
