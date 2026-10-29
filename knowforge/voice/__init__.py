"""knowforge.voice: the ears and mouth of Knowforge.

    from knowforge import voice

    utt = voice.listen()            # hold SPACE, speak, release -> Utterance | None
    voice.speak("Next, slot three.")
    t = voice.transcribe_file("narration.wav")   # Transcript | None

See docs/VOICE_SPEC.md for the contract and knowforge/voice/README.md for setup.
"""

from .api import api_calls_used, listen, speak, transcribe_file, was_cancelled
from .schema import Transcript, Utterance

__all__ = [
    "listen",
    "speak",
    "transcribe_file",
    "Utterance",
    "Transcript",
    "was_cancelled",
    "api_calls_used",
]
