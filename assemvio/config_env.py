"""The one place the .env is loaded and ASSEMVIO_* environment variables are read.

load() puts the repo's .env into os.environ once, never over a variable that is already set, so every paid
client (SAM, Spark, voice) sees the same caps. environment(path) is the mapping a client reads its caps from.

The project was named Knowforge until Oct 2026, so a machine may still set the old KNOWFORGE_* names.
get() reads the new name first; if it isn't set, it reads the old one and logs one deprecation line.
"""
import logging
import os
from collections import ChainMap
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

log = logging.getLogger("assemvio.config_env")

PREFIX = "ASSEMVIO_"
OLD_PREFIX = "KNOWFORGE_"   # deprecated: drop after the hackathon
ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
_loaded = set()             # .env paths already read into os.environ


def load(path=None):
    """Read path (default: the repo's .env) into os.environ, once per file. A variable already set (by the
    shell, or by a caller such as spark_check that forces MAX_API_CALLS=0) is never overwritten."""
    path = Path(path or ENV_FILE).resolve()
    if path not in _loaded:
        _loaded.add(path)
        load_dotenv(path, override=False, encoding="utf-8-sig")    # utf-8-sig: Notepad may save a BOM


def environment(path=None):
    """The mapping to read settings from. No path: load() the repo's .env, then os.environ. A path (a test,
    or a one-off file): os.environ over that file's values, without touching os.environ."""
    if path is None:
        load()
        return os.environ
    values = {k: v for k, v in dotenv_values(path, encoding="utf-8-sig").items() if v is not None}
    return ChainMap(os.environ, values)


def get(name, default=None, environ=None):
    """os.environ.get(name, default) for an ASSEMVIO_* name, falling back to its KNOWFORGE_* twin."""
    if not name.startswith(PREFIX):
        raise ValueError(f"{name} is not an {PREFIX}* name")
    env = os.environ if environ is None else environ
    if name in env:
        return env[name]
    old = OLD_PREFIX + name[len(PREFIX):]
    if old in env:
        log.warning("%s is deprecated; set %s instead", old, name)
        return env[old]
    return default
