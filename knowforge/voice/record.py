"""Push-to-talk recording: hold SPACE to record, release to stop, Esc cancels.

Records mono 16-bit 16 kHz. The input stream opens when recording starts
waiting for SPACE and keeps a 0.3 s pre-roll, so the first syllable isn't
clipped by stream start-up. A 0.15 s post-roll catches the last word if
SPACE is released a little early. Mic blocks captured while speak() is
talking are dropped (see mic_state).

sounddevice and pynput are imported lazily so tests run without audio
hardware. pynput listens globally: SPACE works whichever window has focus.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import mic_state
from .config import RECORD_SAMPLE_RATE

log = logging.getLogger("knowforge.voice")

BLOCK_SECONDS = 0.03
PRE_ROLL_S = 0.3
POST_ROLL_S = 0.15
MIN_RECORD_S = 0.25
MAX_RECORD_S = 60.0

OK = "ok"
CANCELLED = "cancelled"
TOO_SHORT = "too_short"
ERROR = "error"


@dataclass
class Recording:
    status: str
    samples: np.ndarray | None = None  # int16 mono
    sample_rate: int = RECORD_SAMPLE_RATE
    t_press: float = 0.0    # wall-clock epoch seconds
    t_release: float = 0.0


def record_push_to_talk(sample_rate: int = RECORD_SAMPLE_RATE) -> Recording:
    try:
        import sounddevice as sd
        from pynput import keyboard
    except Exception as exc:  # ImportError, or OSError when PortAudio is missing
        log.error("Recording needs sounddevice + pynput "
                  "(pip install -r knowforge/voice/requirements-voice.txt): %s", exc)
        return Recording(ERROR)

    pressed = threading.Event()
    released = threading.Event()
    cancelled = threading.Event()
    times = {"press": 0.0, "release": 0.0}

    def on_press(key):
        if key == keyboard.Key.esc:
            cancelled.set()
        elif key == keyboard.Key.space and not pressed.is_set():  # ignore key-repeat
            times["press"] = time.time()
            pressed.set()

    def on_release(key):
        if key == keyboard.Key.space and pressed.is_set() and not released.is_set():
            times["release"] = time.time()
            released.set()

    block = max(int(sample_rate * BLOCK_SECONDS), 1)
    pre_roll: collections.deque = collections.deque(maxlen=max(int(PRE_ROLL_S / BLOCK_SECONDS), 1))
    captured: list[np.ndarray] = []
    buf_lock = threading.Lock()
    stream_errors: list[str] = []

    def on_audio(indata, frames, time_info, status):
        if status:
            stream_errors.append(str(status))
        chunk = indata[:, 0].copy()
        with buf_lock:
            if mic_state.mic_muted():  # speak() is talking: drop, never record the reply
                pre_roll.clear()
                return
            if pressed.is_set():
                if not captured and pre_roll:
                    captured.extend(pre_roll)
                    pre_roll.clear()
                captured.append(chunk)
            else:
                pre_roll.append(chunk)

    listener = None
    try:
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16",
                            blocksize=block, callback=on_audio):
            while not (pressed.is_set() or cancelled.is_set()):
                pressed.wait(0.02)
            if cancelled.is_set():
                return Recording(CANCELLED)

            deadline = time.monotonic() + MAX_RECORD_S
            while not (released.is_set() or cancelled.is_set()):
                if time.monotonic() > deadline:
                    log.warning("Recording hit %.0f s limit; stopping", MAX_RECORD_S)
                    times["release"] = time.time()
                    break
                released.wait(0.02)
            if cancelled.is_set():
                return Recording(CANCELLED)
            time.sleep(POST_ROLL_S)
    except Exception as exc:  # device missing, permissions, no display for pynput...
        log.error("Recording failed (%s): %s", type(exc).__name__, exc)
        return Recording(ERROR)
    finally:
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass

    if stream_errors:
        log.debug("Audio stream warnings: %s", ", ".join(sorted(set(stream_errors))))
    with buf_lock:
        samples = np.concatenate(captured) if captured else np.zeros(0, dtype=np.int16)

    held = times["release"] - times["press"]
    if held < MIN_RECORD_S or len(samples) == 0:
        log.info("SPACE held %.2f s; too short to transcribe", max(held, 0.0))
        return Recording(TOO_SHORT, samples, sample_rate, times["press"], times["release"])
    return Recording(OK, samples.astype(np.int16), sample_rate, times["press"], times["release"])
