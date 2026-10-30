"""The voice contract: listen(), speak(), transcribe_file().

    listen() -> Utterance | None
    speak(text: str) -> None
    transcribe_file(path: str) -> Transcript   (None on error, per the "never crash" rule)

All three log and return instead of raising.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from . import audio
from .client import MODE_ENDPOINTING, MODE_PUSH_TO_TALK, TranscribeClient
from .config import API_MAX_AUDIO_SECONDS, load_config
from .record import CANCELLED, OK, record_push_to_talk
from .schema import Transcript, Utterance
from .tts import speak  # noqa: F401  (re-exported)

log = logging.getLogger("knowforge.voice")

# Long narrations are split into chunks under the API's 10-minute limit,
# cut at the quietest 30 ms within the last 10 s of each chunk.
CHUNK_SECONDS = 9 * 60
SPLIT_SEARCH_SECONDS = 10

_client: TranscribeClient | None = None
_client_lock = threading.Lock()
_last_cancelled = False


def get_client() -> TranscribeClient:
    """The process-wide client, so every call shares one MAX_API_CALLS budget."""
    global _client
    with _client_lock:
        if _client is None:
            _client = TranscribeClient(load_config())
        return _client


def api_calls_used() -> int:
    return get_client().calls_made


def was_cancelled() -> bool:
    """True if the most recent listen() ended because Esc was pressed."""
    return _last_cancelled


def listen() -> Utterance | None:
    """Hold SPACE to record, release to stop. None on silence, error, or cancel (Esc)."""
    global _last_cancelled
    _last_cancelled = False
    try:
        rec = record_push_to_talk()
        if rec.status == CANCELLED:
            _last_cancelled = True
            return None
        if rec.status != OK or rec.samples is None:
            return None

        client = get_client()
        if audio.is_silent(rec.samples, rec.sample_rate, client.config.silence_dbfs):
            log.info("listen: heard only silence; not calling the API")
            return None

        wav = audio.encode_wav(rec.samples, rec.sample_rate)
        data = client.transcribe_wav(wav, MODE_PUSH_TO_TALK)
        if data is None:
            return None
        text = (data.get("transcript") or "").strip()
        log.info("listen: %.2f s from key release to text", time.time() - rec.t_release)
        if not text:
            log.info("listen: API returned no words")
            return None
        return Utterance(text=text, t_start=rec.t_press, t_end=rec.t_release, confidence=None)
    except Exception as exc:  # last line of defence: never crash the caller
        log.exception("listen failed: %s", exc)
        return None


def _chunk_bounds(samples, rate: int) -> list[tuple[int, int]]:
    total = len(samples)
    max_len = CHUNK_SECONDS * rate
    bounds, start = [], 0
    while total - start > max_len:
        hard_end = start + max_len
        cut = audio.quietest_point(samples, rate, hard_end - SPLIT_SEARCH_SECONDS * rate, hard_end)
        cut = min(max(cut, start + 1), hard_end)
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


def _segments_from_response(data: dict, offset_s: float, chunk_s: float) -> list[Utterance]:
    segments: list[Utterance] = []
    for turn in data.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        text = (turn.get("transcript") or "").strip()
        if not text:
            continue
        try:
            start = float(turn.get("startMs", 0)) / 1000.0
            end = float(turn.get("endMs", turn.get("startMs", 0))) / 1000.0
        except (TypeError, ValueError):
            continue
        segments.append(Utterance(text=text, t_start=round(offset_s + start, 3),
                                  t_end=round(offset_s + end, 3), confidence=None))
    if not segments:  # no turns came back but there is text: one segment for the chunk
        text = (data.get("transcript") or "").strip()
        if text:
            segments.append(Utterance(text=text, t_start=round(offset_s, 3),
                                      t_end=round(offset_s + chunk_s, 3), confidence=None))
    return segments


def transcribe_file(path: str) -> Transcript | None:
    """Expert narration .wav -> timestamped segments (seconds from file start)."""
    started = time.perf_counter()
    try:
        samples, rate = audio.read_wav(path)
        samples, rate = audio.to_api_format(samples, rate)
        duration = round(len(samples) / rate, 3)
        if duration == 0:
            log.error("transcribe_file: %s has no audio", path)
            return None

        client = get_client()
        segments: list[Utterance] = []
        bounds = _chunk_bounds(samples, rate)
        if len(bounds) > 1:
            log.info("transcribe_file: %.0f s file split into %d chunks (API max %d s)",
                     duration, len(bounds), API_MAX_AUDIO_SECONDS)
        for start, end in bounds:
            chunk = samples[start:end]
            if audio.is_silent(chunk, rate, client.config.silence_dbfs):
                continue  # no words to find; save the API call
            data = client.transcribe_wav(audio.encode_wav(chunk, rate), MODE_ENDPOINTING)
            if data is None:
                log.error("transcribe_file: chunk at %.0f s failed; giving up on %s", start / rate, path)
                return None
            segments.extend(_segments_from_response(data, start / rate, len(chunk) / rate))

        log.info("transcribe_file: %s -> %d segments, %.1f s audio, %.2f s total",
                 Path(path).name, len(segments), duration, time.perf_counter() - started)
        return Transcript(segments=segments, duration=duration)
    except audio.AudioError as exc:
        log.error("transcribe_file: %s", exc)
        return None
    except Exception as exc:
        log.exception("transcribe_file failed: %s", exc)
        return None
