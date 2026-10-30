"""Settings for assemvio.voice.

Secrets come only from the repo's ``.env`` file (never from code). The API key
is never logged and never shown in ``repr``.

Keys read from ``.env``:

    META_API_KEY=...           required for any API call
    MAX_API_CALLS=30           hard cap on billed API calls (0 or unset: no calls)
    ASSEMVIO_VOICE_MAX=10      optional: a lower cap for voice alone; wins over MAX_API_CALLS
    ASSEMVIO_VOICE_MAX_MIN=10  optional: open-socket minutes per day for the always-on Listener (default 10)
    VOICE_SILENCE_DBFS=-42     optional: frame level that counts as "voice"
    VOICE_KEYWORDS=a,b,c       optional: words to bias recognition toward
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from .. import config_env
from ..budget import LEDGER

log = logging.getLogger("assemvio.voice")

# From Meta's official docs (dev.meta.ai/docs/speech-to-text), checked 2026-10-28.
API_URL = "https://api.meta.ai/v1/asr/transcribe"
MODEL_ID = "muse-voice-transcribe-1.0"
API_SAMPLE_RATES = (16_000, 24_000)  # mono, 16-bit PCM WAV only
API_MAX_AUDIO_SECONDS = 10 * 60
API_MAX_BODY_BYTES = 32 * 1024 * 1024

RECORD_SAMPLE_RATE = 16_000  # contract: record mono 16-bit 16 kHz
DEFAULT_MAX_API_CALLS = 0  # CLAUDE.md rule 1: no stated budget means zero calls
DEFAULT_SILENCE_DBFS = -42.0
DEFAULT_MAX_OPEN_MINUTES = 10.0  # stated by the builder (Oct 29): Listener socket minutes per day

# assemvio/voice/config.py -> repo root is two levels above the package dir.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "cache" / "voice"


def parse_env_file(path: Path) -> dict[str, str]:
    """Read a .env file with python-dotenv (CLAUDE.md), the same parser perceive.py uses.
    Returns the values without touching os.environ; keys with no value are dropped."""
    values = dotenv_values(path, encoding="utf-8-sig")  # utf-8-sig: Notepad may save a BOM
    return {k: v for k, v in values.items() if v is not None}


def find_env_file() -> Path | None:
    """Look for .env at the repo root, then in the current directory and its parents."""
    candidates = [REPO_ROOT, Path.cwd(), *Path.cwd().parents]
    for directory in candidates:
        path = directory / ".env"
        if path.is_file():
            return path
    return None


def _int(value: str | None, default: int, name: str) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        log.warning("%s=%r is not a whole number; using %d", name, value, default)
        return default
    return max(parsed, 0)


def _float(value: str | None, default: float, name: str) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, value, default)
        return default


def _minutes(value: str | None) -> float:
    """ASSEMVIO_VOICE_MAX_MIN: unset -> the default; unreadable -> 0 (no stated budget, no sockets)."""
    if value is None or value == "":
        return DEFAULT_MAX_OPEN_MINUTES
    try:
        return max(float(value), 0.0)
    except ValueError:
        log.warning("ASSEMVIO_VOICE_MAX_MIN=%r is not a number; no realtime sessions", value)
        return 0.0


@dataclass(frozen=True)
class VoiceConfig:
    api_key: str | None = field(default=None, repr=False)
    max_api_calls: int = DEFAULT_MAX_API_CALLS
    cache_dir: Path = DEFAULT_CACHE_DIR
    ledger: Path = LEDGER  # the daily call count shared with every other paid client (assemvio/budget.py)
    silence_dbfs: float = DEFAULT_SILENCE_DBFS
    max_open_minutes: float = DEFAULT_MAX_OPEN_MINUTES
    keywords: tuple[str, ...] = ()
    api_url: str = API_URL
    model: str = MODEL_ID
    timeout_s: float = 30.0

    def __repr__(self) -> str:  # never print the key
        key_state = "set" if self.api_key else "missing"
        return (
            f"VoiceConfig(api_key=<{key_state}>, max_api_calls={self.max_api_calls}, "
            f"cache_dir={str(self.cache_dir)!r}, model={self.model!r})"
        )


def load_config(env_file: Path | None = None) -> VoiceConfig:
    """Build settings from .env via config_env (os.environ wins over the file). The API key is read from
    .env only. With env_file the file is read without touching os.environ (tests, one-off files)."""
    path = env_file or find_env_file()
    if path is None:
        log.warning("No .env file found; create .env at the repo root with META_API_KEY")
    try:
        # The repo's own .env goes through config_env.load() (into os.environ, once); any other file is overlaid.
        own = env_file is None and path is not None and path.resolve() == config_env.ENV_FILE.resolve()
        env = config_env.environment(None if own or path is None else path)
    except OSError as exc:
        log.error("Could not read %s: %s", path, exc)
        env = os.environ

    api_key = env.get("META_API_KEY") or None
    if not api_key:
        log.warning("META_API_KEY is not set in .env; API calls will be skipped")

    max_name = "ASSEMVIO_VOICE_MAX"
    max_calls_raw = config_env.get(max_name, environ=env)
    if max_calls_raw is None:
        max_name = "MAX_API_CALLS"
        max_calls_raw = env.get(max_name)
    if max_calls_raw is None:
        log.warning("MAX_API_CALLS not set in .env; no API calls will be made")

    keywords = tuple(
        k.strip() for k in env.get("VOICE_KEYWORDS", "").split(",") if k.strip()
    )

    return VoiceConfig(
        api_key=api_key,
        max_api_calls=_int(max_calls_raw, DEFAULT_MAX_API_CALLS, max_name),
        silence_dbfs=_float(env.get("VOICE_SILENCE_DBFS"), DEFAULT_SILENCE_DBFS, "VOICE_SILENCE_DBFS"),
        max_open_minutes=_minutes(config_env.get("ASSEMVIO_VOICE_MAX_MIN", environ=env)),
        keywords=keywords,
    )
