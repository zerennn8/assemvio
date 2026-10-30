"""Data types from the voice contract (docs/VOICE_SPEC.md).

    Utterance  = {text, t_start, t_end, confidence}
    Transcript = {segments: [Utterance], duration}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Utterance:
    text: str
    t_start: float  # seconds (listen: wall-clock epoch; transcribe_file: from file start)
    t_end: float
    # Muse Voice Transcribe returns no confidence scores (per Meta's docs), so this is None.
    confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Transcript:
    segments: list[Utterance] = field(default_factory=list)
    duration: float = 0.0  # seconds of audio in the file

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def to_dict(self) -> dict:
        return {"segments": [s.to_dict() for s in self.segments], "duration": self.duration}
