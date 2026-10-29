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

import logging
import threading
import time

from . import mic_state

log = logging.getLogger("knowforge.voice")

SPEECH_RATE_WPM = 175

_engine = None
_engine_lock = threading.Lock()


def _get_engine():
    global _engine
    if _engine is None:
        import pyttsx3  # lazy: tests don't need an audio stack

        _engine = pyttsx3.init()
        try:
            _engine.setProperty("rate", SPEECH_RATE_WPM)
        except Exception:
            pass
    return _engine


def _reset_engine() -> None:
    global _engine
    try:
        if _engine is not None:
            _engine.stop()
    except Exception:
        pass
    _engine = None


def speak(text: str) -> None:
    """Say ``text`` through the default output. Blocks until done. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return
    with _engine_lock:
        mic_state.start_speaking()
        started = time.perf_counter()
        try:
            engine = _get_engine()
            engine.say(text)
            engine.runAndWait()
            log.info("speak %.2f s (%d chars)", time.perf_counter() - started, len(text))
        except Exception as exc:
            log.error("Text-to-speech failed (%s): %s", type(exc).__name__, exc)
            _reset_engine()  # next call starts fresh
        finally:
            mic_state.stop_speaking()
