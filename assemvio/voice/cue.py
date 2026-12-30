"""A short tick that marks a camera look (shape check), so the pause has a sound instead of a word.

tick() returns at once; the sound plays on a background thread while the caller goes on to the shape check
(sounddevice.play itself takes ~0.35 s, 1.4 s the first time, to open its stream before returning).
60 ms of a 1.5 kHz tone with a fast attack and an exponential fade: short enough to sit under 0.3 s with
room, and it ends at ~0 so the speaker doesn't click. Never raises: a missing output device costs the cue, not the check.
"""
import logging
import threading

import numpy as np

log = logging.getLogger("assemvio.voice")

RATE = 16_000
TICK_S = 0.06
TICK_HZ = 1500
LEVEL = 0.35     # of full scale; earbuds are close


def tick_samples(rate=RATE):
    """(int16 mono samples, rate) of one tick."""
    t = np.arange(int(TICK_S * rate)) / rate
    envelope = np.minimum(t / 0.002, 1.0) * np.exp(-t / 0.012)   # 2 ms attack, 12 ms decay
    return (LEVEL * 32767 * envelope * np.sin(2 * np.pi * TICK_HZ * t)).astype(np.int16), rate


PREWARM_S = 0.05


def _play(play, make, what):
    try:
        if play is None:
            import sounddevice   # lazy: tests and machines without audio never load it

            def play(data, rate, blocking):
                sounddevice.play(data, rate, blocking=blocking)
        samples, rate = make()
        play(samples, rate, blocking=False)
    except Exception as exc:
        log.warning("%s failed (%s): %s", what, type(exc).__name__, exc)


def _start(play, make, what):
    thread = threading.Thread(target=_play, args=(play, make, what), daemon=True)
    thread.start()
    return thread


def tick(play=None):
    """Start the tick and return without waiting for it (the thread, for tests to join).
    play(data, rate, blocking) defaults to sounddevice's."""
    return _start(play, tick_samples, "tick")


def prewarm(play=None):
    """Play PREWARM_S of silence now, so PortAudio is open (~1.4 s the first time) before the first tick."""
    return _start(play, lambda: (np.zeros(int(PREWARM_S * RATE), np.int16), RATE), "audio prewarm")
