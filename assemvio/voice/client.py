"""HTTP client for Muse Voice Transcribe's file endpoint.

Rules this enforces (docs/VOICE_SPEC.md + onboarding):
  * Every request that gets a response counts against MAX_API_CALLS, except 429.
  * Calls are counted per day in the ledger shared with every paid client (assemvio/budget.py);
    once today's MAX_API_CALLS is reached, no more requests are sent.
  * On 429: wait 1 s, 2 s, 4 s and retry -- at most 3 retries, never unbounded.
  * Responses are cached on disk by sha256(settings + audio), so the same
    audio with the same settings never triggers a second call.
  * Never raises, except ApiDisabled (ASSEMVIO_API_MAX_CALLS=0): failures are logged and return None.
  * The API key is sent only in the Authorization header and never logged.

API shape (dev.meta.ai/docs/speech-to-text, checked 2026-10-28):
  POST https://api.meta.ai/v1/asr/transcribe
  Authorization: Bearer <META_API_KEY>
  multipart/form-data:
    request = {"model": ..., "mode": ..., "audioEncoding": "WAV", ...}  (application/json)
    audio   = <the WAV file>
  -> {"sessionId", "transcript", "audioDurationMs", "turns": [{turnId, startMs, endMs, transcript}]}
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import requests

from ..budget import BudgetExceeded, DailyBudget, check_enabled
from .audio import audio_hash
from .config import API_MAX_BODY_BYTES, VoiceConfig

log = logging.getLogger("assemvio.voice")

RETRY_DELAYS_429 = (1.0, 2.0, 4.0)  # at most 3 retries

MODE_PUSH_TO_TALK = "PUSH_TO_TALK"  # one transcript, no turns
MODE_ENDPOINTING = "ENDPOINTING"    # transcript + turns with startMs/endMs


class TranscribeClient:
    def __init__(
        self,
        config: VoiceConfig,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._session = session or requests.Session()
        self._sleep = sleep
        self._lock = threading.Lock()
        # Today's calls live in the ledger every paid client shares, so SAM and voice draw from one
        # MAX_API_CALLS pool and a restart doesn't reset it. _calls only counts this process's calls.
        self.budget = DailyBudget(config.max_api_calls, config.ledger)
        self._calls = 0

    # ---- budget -------------------------------------------------------------

    @property
    def calls_made(self) -> int:
        return self._calls

    @property
    def calls_remaining(self) -> int:
        return max(self.config.max_api_calls - self.budget.used, 0)

    def _reserve_call(self) -> bool:
        """Claim one slot of the budget before sending. Released again on 429/no response."""
        with self._lock:
            try:
                self.budget.spend("voice transcribe")
            except BudgetExceeded:
                return False
            self._calls += 1
            return True

    def _release_call(self) -> None:
        with self._lock:
            self.budget.refund()
            self._calls = max(self._calls - 1, 0)

    # ---- cache --------------------------------------------------------------

    def _cache_path(self, key: str) -> Path:
        return self.config.cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> dict | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            response = entry["response"]
            return response if isinstance(response, dict) else None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable cache entry %s: %s", path.name, exc)
            return None

    def _cache_put(self, key: str, settings: dict, response: dict) -> None:
        try:
            self.config.cache_dir.mkdir(parents=True, exist_ok=True)
            entry = {"settings": settings, "response": response, "cached_at": time.time()}
            fd, tmp = tempfile.mkstemp(dir=self.config.cache_dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f)
            os.replace(tmp, self._cache_path(key))
        except OSError as exc:
            log.warning("Could not write voice cache: %s", exc)

    # ---- request ------------------------------------------------------------

    def settings_for(self, mode: str) -> dict:
        settings = {"model": self.config.model, "mode": mode, "audioEncoding": "WAV"}
        if self.config.keywords:
            settings["keywords"] = list(self.config.keywords)
        return settings

    def transcribe_wav(self, wav_bytes: bytes, mode: str = MODE_PUSH_TO_TALK) -> dict | None:
        """Transcribe one API-ready WAV. Returns the response JSON or None."""
        settings = self.settings_for(mode)
        settings_json = json.dumps(settings, sort_keys=True)
        key = audio_hash(wav_bytes, settings_json)

        cached = self._cache_get(key)
        if cached is not None:
            log.info("voice cache hit %s (no API call)", key[:12])
            return cached

        check_enabled("voice transcribe")   # raises ApiDisabled: the one exception to "never raises"
        if not self.config.api_key:
            log.error("META_API_KEY missing from .env; not calling the API")
            return None
        if len(wav_bytes) > API_MAX_BODY_BYTES - 64 * 1024:
            log.error("Audio is %.1f MB; the API limit is 32 MB per request", len(wav_bytes) / 1e6)
            return None

        headers = {"Authorization": f"Bearer {self.config.api_key}", "Accept": "application/json"}
        files = {
            "request": (None, settings_json, "application/json"),
            "audio": ("audio.wav", wav_bytes, "audio/wav"),
        }

        for attempt in range(len(RETRY_DELAYS_429) + 1):
            if not self._reserve_call():
                log.error(
                    "MAX_API_CALLS=%d reached for today; no more API calls. "
                    "If you didn't expect this, tell Zeren (possible usage spike).",
                    self.config.max_api_calls,
                )
                return None

            started = time.perf_counter()
            try:
                resp = self._session.post(
                    self.config.api_url, headers=headers, files=files, timeout=self.config.timeout_s
                )
            except requests.RequestException as exc:
                self._release_call()  # no response -> not counted
                log.error("Transcribe request failed (%s): %s", type(exc).__name__, exc)
                return None
            elapsed = time.perf_counter() - started

            if resp.status_code == 429:
                self._release_call()  # 429 is not counted (and not billed)
                if attempt < len(RETRY_DELAYS_429):
                    delay = RETRY_DELAYS_429[attempt]
                    log.warning("API rate limited (429); retry %d/%d in %.0f s",
                                attempt + 1, len(RETRY_DELAYS_429), delay)
                    self._sleep(delay)
                    continue
                log.error("API still rate limited after %d retries; giving up", len(RETRY_DELAYS_429))
                return None

            log.info("transcribe API call %.2f s (HTTP %d, %s, call %d/%d today)",
                     elapsed, resp.status_code, mode, self.budget.used, self.config.max_api_calls)
            if self.calls_remaining <= max(self.config.max_api_calls // 5, 1):
                log.warning("Only %d API calls left (MAX_API_CALLS=%d)",
                            self.calls_remaining, self.config.max_api_calls)

            if not resp.ok:
                log.error("Transcribe failed: HTTP %d %s", resp.status_code, (resp.text or "")[:300])
                return None
            try:
                data = resp.json()
            except ValueError:
                log.error("Transcribe returned non-JSON body: %s", (resp.text or "")[:300])
                return None
            if not isinstance(data, dict) or not isinstance(data.get("transcript", ""), str):
                log.error("Transcribe returned an unexpected shape: %s", str(data)[:300])
                return None

            self._cache_put(key, settings, data)
            return data

        return None  # unreachable; keeps the loop's bound explicit
