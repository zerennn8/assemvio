"""The one place ASSEMVIO_* environment variables are read.

The project was named Knowforge until Oct 2026, so a machine may still set the old KNOWFORGE_* names.
get() reads the new name first; if it isn't set, it reads the old one and logs one deprecation line.
"""
import logging
import os

log = logging.getLogger("assemvio.config_env")

PREFIX = "ASSEMVIO_"
OLD_PREFIX = "KNOWFORGE_"   # deprecated: drop after the hackathon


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
