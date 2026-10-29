"""Settings for knowforge.voice.

Secrets come only from the repo's ``.env`` file (never from code). The API key
is never logged and never shown in ``repr``.

Keys read from ``.env``:

    META_API_KEY=...           required for any API call
    MAX_API_CALLS=30           hard cap on billed API calls (0 or unset: no calls)
    VOICE_SILENCE_DBFS=-42     optional: frame level that counts as "voice"
    VOICE_KEYWORDS=a,b,c       optional: words to bias recognition toward
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..budget import LEDGER

log = logging.getLogger("knowforge.voice")

# From Meta's official docs (dev.meta.ai/docs/speech-to-text), checked 2026-10-28.
API_URL = "https://api.meta.ai/v1/asr/transcribe"
MODEL_ID = "muse-voice-transcribe-1.0"
API_SAMPLE_RATES = (16_000, 24_000)  # mono, 16-bit PCM WAV only
API_MAX_AUDIO_SECONDS = 10 * 60
API_MAX_BODY_BYTES = 32 * 1024 * 1024

RECORD_SAMPLE_RATE = 16_000  # contract: record mono 16-bit 16 kHz
DEFAULT_MAX_API_CALLS = 0  # CLAUDE.md rule 1: no stated budget means zero calls
DEFAULT_SILENCE_DBFS = -42.0

# knowforge/voice/config.py -> repo root is two levels above the package dir.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "cache" / "voice"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file (comments, blank lines, quotes, ``export``)."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:  # inline comment on an unquoted value
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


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


@dataclass(frozen=True)
class VoiceConfig:
    api_key: str | None = field(default=None, repr=False)
    max_api_calls: int = DEFAULT_MAX_API_CALLS
    cache_dir: Path = DEFAULT_CACHE_DIR
    ledger: Path = LEDGER  # the daily call count shared with every other paid client (knowforge/budget.py)
    silence_dbfs: float = DEFAULT_SILENCE_DBFS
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
    """Build settings from .env. The API key is read from .env only."""
    path = env_file or find_env_file()
    env: dict[str, str] = {}
    if path is None:
        log.warning("No .env file found; create .env at the repo root with META_API_KEY")
    else:
        try:
            env = parse_env_file(path)
        except OSError as exc:
            log.error("Could not read %s: %s", path, exc)

    api_key = env.get("META_API_KEY") or None
    if not api_key:
        log.warning("META_API_KEY is not set in .env; API calls will be skipped")

    max_calls_raw = env.get("MAX_API_CALLS", os.environ.get("MAX_API_CALLS"))
    if max_calls_raw is None:
        log.warning("MAX_API_CALLS not set in .env; no API calls will be made")

    keywords = tuple(
        k.strip() for k in env.get("VOICE_KEYWORDS", "").split(",") if k.strip()
    )

    return VoiceConfig(
        api_key=api_key,
        max_api_calls=_int(max_calls_raw, DEFAULT_MAX_API_CALLS, "MAX_API_CALLS"),
        silence_dbfs=_float(env.get("VOICE_SILENCE_DBFS"), DEFAULT_SILENCE_DBFS, "VOICE_SILENCE_DBFS"),
        keywords=keywords,
    )
