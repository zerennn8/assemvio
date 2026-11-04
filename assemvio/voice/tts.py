"""speak(text) with pyttsx3 (Windows SAPI5): the fallback voice under assemvio.tts_piper.speak.

Blocks until the line has been said, mutes the mic meanwhile (mic_state), and never raises: a missing audio
device costs the words, not the check. Rebuilt Nov 4 from the public interface only (tests, call sites).
"""
import gc
import logging
import threading

from . import mic_state

log = logging.getLogger("assemvio.voice")

SPEECH_RATE_WPM = 175   # pyttsx3's default is 200; a bit slower is easier to follow with a part in hand (builder's call)

_lock = threading.Lock()   # one SAPI engine at a time, whichever thread speaks


def _new_engine():
    import pyttsx3   # lazy: tests and machines without an audio stack never load it
    engine = pyttsx3.init()
    engine.setProperty("rate", SPEECH_RATE_WPM)
    return engine


def _release(engine):
    try:
        engine.stop()
    except Exception as exc:
        log.warning("pyttsx3 stop failed (%s): %s", type(exc).__name__, exc)


def speak(text):
    """Say text through the default output; blank or None says nothing.

    Every call builds its own engine: with pyttsx3 2.99 on SAPI5 a reused engine returns from runAndWait() in
    ~0.3 s having said nothing (seen live, Oct 28). pyttsx3.init() returns its cached engine while any
    reference to it is alive, so the old one is dropped and collected before the next call."""
    if text is None or not str(text).strip():
        return
    with _lock:
        mic_state.start_speaking()
        engine = None
        try:
            engine = _new_engine()
            engine.say(str(text))
            engine.runAndWait()
        except Exception as exc:
            log.error("pyttsx3 speak failed (%s): %s", type(exc).__name__, exc)
        finally:
            if engine is not None:
                _release(engine)
            engine = None
            gc.collect()
            mic_state.stop_speaking()
