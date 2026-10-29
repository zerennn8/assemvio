"""speak(): offline text-to-speech with pyttsx3.

Meta's Model API has no text-to-speech model (dev.meta.ai/docs/models lists
none with audio output, checked 2026-10-28), so per the spec we use pyttsx3
behind speak(). Swap the engine here if a Meta TTS appears; callers won't change.

Audio goes to the system's default output device, so set the earbuds as the
default output. The mic is muted for the whole call plus a short tail.
Call speak() from one thread (ideally the main thread): pyttsx3 isn't thread
safe, and on Windows its SAPI5 driver is tied to the thread that created it.
"""

from __future__ import annotations

import gc
import logging
import threading
import time

from . import mic_state

log = logging.getLogger("knowforge.voice")

SPEECH_RATE_WPM = 175

_engine_lock = threading.Lock()


def _new_engine():
    import pyttsx3  # lazy: tests don't need an audio stack

    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", SPEECH_RATE_WPM)
    except Exception:
        pass
    return engine


def _release(engine) -> None:
    try:
        engine.stop()
    except Exception:
        pass
    # pyttsx3.init() hands back a cached engine while any reference to it lives (a weak-value dict),
    # and its objects hold reference cycles, so collect now or the next init() gets this one back.
    del engine
    gc.collect()


def speak(text: str) -> None:
    """Say ``text`` through the default output. Blocks until done. Never raises.

    A fresh engine per call: pyttsx3 2.99's SAPI5 driver says nothing after its first
    runAndWait() (a reused engine returns in ~0.3 s, silent). Costs ~0.1 s per phrase."""
    if not isinstance(text, str) or not text.strip():
        return
    with _engine_lock:
        mic_state.start_speaking()
        started = time.perf_counter()
        engine = None
        try:
            engine = _new_engine()
            engine.say(text)
            engine.runAndWait()
            log.info("speak %.2f s (%d chars)", time.perf_counter() - started, len(text))
        except Exception as exc:
            log.error("Text-to-speech failed (%s): %s", type(exc).__name__, exc)
        finally:
            if engine is not None:
                _release(engine)
            mic_state.stop_speaking()
