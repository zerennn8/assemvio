"""Plain data the voice module hands to the rest of the code. Times are seconds."""
from dataclasses import dataclass
from typing import List, Optional


class VoiceError(Exception):
    pass


@dataclass(frozen=True)
class Utterance:
    """One push-to-talk press. t_start/t_end are on the Voice clock (time.monotonic by default): the key-down
    and key-up instants. confidence is None because Muse Voice Transcribe returns no confidence score."""
    text: str
    t_start: float
    t_end: float
    confidence: Optional[float] = None


@dataclass(frozen=True)
class Segment:
    text: str
    t_start: float      # seconds from the start of the audio
    t_end: float
    speaker: Optional[str] = None


@dataclass(frozen=True)
class Transcript:
    text: str
    segments: List[Segment]
    duration_s: float

    def to_dict(self):
        return {"text": self.text, "duration_s": self.duration_s,
                "segments": [vars(s) for s in self.segments]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["text"], [Segment(**s) for s in d["segments"]], d["duration_s"])
