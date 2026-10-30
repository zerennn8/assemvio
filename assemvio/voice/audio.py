"""WAV reading, conversion to the API's format, silence detection, hashing.

The API accepts only RIFF/WAVE, mono, 16-bit PCM at 16 or 24 kHz. Anything
else is converted here: downmixed, resampled to 16 kHz, re-encoded without
metadata. Files the stdlib ``wave`` module can't parse (e.g. 32-bit float WAV)
are decoded with ffmpeg if it's on PATH.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import API_SAMPLE_RATES, DEFAULT_SILENCE_DBFS, RECORD_SAMPLE_RATE

FRAME_SECONDS = 0.03
MIN_VOICED_SECONDS = 0.15


class AudioError(Exception):
    """Audio can't be read or converted."""


def _pcm_to_float(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:  # unsigned 8-bit
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        return ints.astype(np.float32) / float(1 << 23)
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    raise AudioError(f"unsupported sample width: {sample_width} bytes")


def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(f"{path.name}: not a plain PCM WAV and ffmpeg is not installed")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path),
           "-ac", "1", "-ar", str(RECORD_SAMPLE_RATE), "-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioError(f"ffmpeg failed on {path.name}: {exc}") from exc
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise AudioError(f"ffmpeg failed on {path.name}: {msg}")
    return _pcm_to_float(proc.stdout, 2), RECORD_SAMPLE_RATE


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 in [-1, 1] plus its sample rate."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"file not found: {path}")
    try:
        with wave.open(str(path), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return _decode_with_ffmpeg(path)
    samples = _pcm_to_float(raw, width)
    usable = len(samples) - (len(samples) % channels)
    samples = samples[:usable].reshape(-1, channels)
    mono = samples.mean(axis=1) if channels > 1 else samples[:, 0]
    return mono.astype(np.float32), rate


def _lowpass(x: np.ndarray, cutoff: float, taps: int = 101) -> np.ndarray:
    """Windowed-sinc FIR low-pass; ``cutoff`` in cycles/sample (0 < cutoff < 0.5)."""
    # np.convolve "same" returns max(len(x), taps) samples, so a clip shorter than the filter would grow.
    # An odd filter no longer than the clip keeps the length (and stays centred).
    taps = max(1, min(taps, len(x) if len(x) % 2 else len(x) - 1))
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    h /= h.sum()
    return np.convolve(x, h, mode="same").astype(np.float32)


def resample(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out or len(x) == 0:
        return x.astype(np.float32)
    if rate_out < rate_in:  # anti-alias before decimating
        x = _lowpass(x, 0.45 * rate_out / rate_in)
    n_out = int(round(len(x) * rate_out / rate_in))
    positions = np.arange(n_out) * (rate_in / rate_out)
    return np.interp(positions, np.arange(len(x)), x).astype(np.float32)


def to_int16(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.int16:
        return x
    return (np.clip(x, -1.0, 1.0) * 32767.0).round().astype(np.int16)


def to_api_format(samples: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    """Return int16 mono samples at a rate the API accepts (16 or 24 kHz)."""
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768.0
    if rate not in API_SAMPLE_RATES:
        samples = resample(samples, rate, RECORD_SAMPLE_RATE)
        rate = RECORD_SAMPLE_RATE
    return to_int16(samples), rate


def encode_wav(samples: np.ndarray, rate: int) -> bytes:
    """Encode mono samples as a bare 16-bit PCM WAV (no metadata chunks)."""
    pcm = to_int16(samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


def frame_levels_dbfs(samples: np.ndarray, rate: int) -> np.ndarray:
    """RMS level of each 30 ms frame, in dBFS."""
    x = samples.astype(np.float32)
    if samples.dtype == np.int16:
        x = x / 32768.0
    frame = max(int(rate * FRAME_SECONDS), 1)
    n = len(x) // frame
    if n == 0:
        return np.array([], dtype=np.float32)
    frames = x[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


def voiced_seconds(samples: np.ndarray, rate: int, threshold_dbfs: float = DEFAULT_SILENCE_DBFS) -> float:
    levels = frame_levels_dbfs(samples, rate)
    return float(np.count_nonzero(levels > threshold_dbfs)) * FRAME_SECONDS


def is_silent(samples: np.ndarray, rate: int, threshold_dbfs: float = DEFAULT_SILENCE_DBFS) -> bool:
    """True when under 0.15 s of the clip is louder than ``threshold_dbfs``."""
    return voiced_seconds(samples, rate, threshold_dbfs) < MIN_VOICED_SECONDS


def quietest_point(samples: np.ndarray, rate: int, start: int, end: int) -> int:
    """Index of the start of the quietest 30 ms frame in samples[start:end]."""
    levels = frame_levels_dbfs(samples[start:end], rate)
    if len(levels) == 0:
        return end
    frame = max(int(rate * FRAME_SECONDS), 1)
    return start + int(np.argmin(levels)) * frame


def audio_hash(wav_bytes: bytes, settings_key: str = "") -> str:
    h = hashlib.sha256()
    h.update(settings_key.encode("utf-8"))
    h.update(b"\n")
    h.update(wav_bytes)
    return h.hexdigest()
