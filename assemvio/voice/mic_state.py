"""Is Assemvio talking right now? One process-wide flag, set by speak() while a line plays.

Voice input left the submission on Nov 4, so nothing listens today; the flag stays because speak() keeps the
promise "the mic is muted while we talk" for any future input path, and tests pin it.

mic_muted() is True while speaking and for TAIL_S after, so the room's echo of the last word isn't heard as
the worker. Speaking can nest (the Piper path falls back to pyttsx3 mid-line): a depth count keeps the flag set
until the outermost speaker stops.
"""
import threading
import time

TAIL_S = 0.3   # echo guard after the last word; a guess, not measured

_speaking = threading.Event()
_depth = 0
_depth_lock = threading.Lock()
_last_speech_end = 0.0   # time.monotonic() when the last line ended


def start_speaking():
    global _depth
    with _depth_lock:
        _depth += 1
        _speaking.set()


def stop_speaking():
    global _depth, _last_speech_end
    with _depth_lock:
        _depth = max(0, _depth - 1)
        if _depth == 0:
            _last_speech_end = time.monotonic()
            _speaking.clear()


def mic_muted():
    return _speaking.is_set() or time.monotonic() - _last_speech_end < TAIL_S
