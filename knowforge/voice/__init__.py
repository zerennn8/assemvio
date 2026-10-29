"""Voice contract:

    listen() -> Utterance                  hold space to talk; text + key-down/up times
    speak(text) -> None                    TTS to the earbuds, blocks until done, mic muted meanwhile
    transcribe_file(path) -> Transcript    expert narration -> timestamped segments (plan input)

Imports nothing from the perception or rig code. Every paid Muse call is counted against
budget.MAX_API_CALLS (zero until a budget is stated) and cached by audio hash.
"""
from .types import Segment, Transcript, Utterance, VoiceError

_voice = None


def _default():
    global _voice
    if _voice is None:
        from .io import default_voice
        _voice = default_voice()
    return _voice


def listen():
    return _default().listen()


def speak(text):
    _default().speak(text)


def transcribe_file(path):
    return _default().transcriber.transcribe_file(path)


__all__ = ["Segment", "Transcript", "Utterance", "VoiceError", "listen", "speak", "transcribe_file"]
