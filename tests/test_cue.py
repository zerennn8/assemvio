"""assemvio/voice/cue.py: the short tick that marks a shape look, played without blocking."""
import unittest

import numpy as np

from assemvio.voice import cue


class TickTests(unittest.TestCase):
    def test_tick_is_short_audible_and_ends_quietly(self):
        samples, rate = cue.tick_samples()
        self.assertEqual(samples.dtype, np.int16)
        self.assertLess(len(samples) / rate, 0.3)                       # builder, Oct 29: < 0.3 s
        self.assertGreater(np.abs(samples).max(), 3000)                   # loud enough to hear in an earbud
        self.assertLess(np.abs(samples[-int(0.005 * rate):]).max(), 300)  # faded out: no click at the end

    def test_tick_does_not_wait_for_the_sound(self):
        calls = []
        cue.tick(play=lambda data, rate, blocking: calls.append((len(data), rate, blocking))).join(2.0)
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][2])

    def test_tick_returns_before_a_slow_player_is_done(self):
        # sounddevice.play takes ~0.35 s (1.4 s the first time) to open its stream before returning, measured
        # on this machine; the shape check must not wait for that.
        import threading
        import time
        done = threading.Event()

        def slow(data, rate, blocking):
            time.sleep(0.5)
            done.set()

        t = time.perf_counter()
        cue.tick(play=slow)
        self.assertLess(time.perf_counter() - t, 0.05)
        self.assertTrue(done.wait(2.0))

    def test_prewarm_plays_50_ms_of_silence_without_waiting(self):
        # The first sounddevice.play opens PortAudio (~1.4 s here); doing it at startup keeps the first tick on time.
        calls = []
        cue.prewarm(play=lambda data, rate, blocking: calls.append((data.copy(), rate, blocking))).join(2.0)
        data, rate, blocking = calls[0]
        self.assertAlmostEqual(len(data) / rate, 0.05, places=3)
        self.assertFalse(data.any())
        self.assertFalse(blocking)

    def test_tick_never_raises(self):
        def broken(*a, **k):
            raise RuntimeError("no output device")
        with self.assertLogs("assemvio.voice", level="WARNING"):
            cue.tick(play=broken).join(2.0)


if __name__ == "__main__":
    unittest.main()
