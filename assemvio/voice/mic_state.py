"""Shared "is the speaker talking?" state, so the mic drops audio while speak() runs.

speak() marks itself as talking; the recorder discards every mic block captured
while it talks and for a short tail afterwards (earbud/driver buffers draining).
"""

from __future__ import annotations

import threading
import time

TAIL_GUARD_S = 0.3

_speaking = threading.Event()
_last_speech_end = 0.0
_lock = threading.Lock()


def start_speaking() -> None:
    _speaking.set()


def stop_speaking() -> None:
    global _last_speech_end
    with _lock:
        _last_speech_end = time.monotonic()
    _speaking.clear()


def mic_muted() -> bool:
    if _speaking.is_set():
        return True
    with _lock:
        return time.monotonic() - _last_speech_end < TAIL_GUARD_S
