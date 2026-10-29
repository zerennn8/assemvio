"""Regenerate the synthetic .wav fixtures for tests/test_voice.py.

    python tests/fixtures/voice/make_fixtures.py

These are tones and near-silence, not speech: the tests never call the API,
so they only need audio with known format, length and loudness. Record real
speech fixtures (e.g. a 30 s narration) next to these for transcribe_file work.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def write(name: str, samples: np.ndarray, rate: int, width: int = 2) -> None:
    samples = np.atleast_2d(samples.T).T if samples.ndim == 1 else samples
    channels = samples.shape[1]
    if width == 2:
        pcm = (np.clip(samples, -1, 1) * 32767).round().astype("<i2").tobytes()
    elif width == 1:
        pcm = ((np.clip(samples, -1, 1) * 127) + 128).round().astype(np.uint8).tobytes()
    else:
        raise ValueError(width)
    with wave.open(str(HERE / name), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)


def tone(seconds: float, rate: int, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    env = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.02)  # 20 ms fade in/out
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def hiss(seconds: float, rate: int, amp: float = 1e-4) -> np.ndarray:
    return (amp * rng.standard_normal(int(seconds * rate))).astype(np.float32)


def main() -> None:
    write("silence_16k.wav", hiss(1.0, 16_000), 16_000)
    write("tone_16k.wav", tone(1.0, 16_000), 16_000)
    left, right = tone(1.5, 44_100, 220), tone(1.5, 44_100, 330)
    write("stereo_44k.wav", np.stack([left, right], axis=1), 44_100)
    write("tone_8bit_22k.wav", tone(0.5, 22_050), 22_050, width=1)
    narration = np.concatenate([tone(1.2, 16_000), hiss(0.6, 16_000), tone(1.2, 16_000, 330)])
    write("narration_3s_16k.wav", narration, 16_000)
    print("fixtures written to", HERE)


if __name__ == "__main__":
    main()
