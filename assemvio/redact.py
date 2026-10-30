"""redact(text): mask secrets before text reaches a log or a terminal (CLAUDE.md rule 2: never print keys).

Masks the API key's value wherever it appears, "Bearer <token>", and key=value / key: value pairs whose key
contains key, token or secret. install() puts RedactFilter on every logging handler, so log messages and the
tracebacks of logged exceptions go through redact(); it also routes uncaught exceptions through it.
"""
import logging
import os
import re
import sys
import traceback

KEY_ENVS = ("META_API_KEY",)    # read from os.environ at redact time; .env itself is never opened here
MASK = "***"
_extra = set()                  # secrets that never reach os.environ (voice reads .env into its own dict)

_BEARER = re.compile(r"(\bBearer\s+)[A-Za-z0-9._~+/=-]+")
_ASSIGN = re.compile(r"""(\b[\w.-]*(?:key|token|secret)[\w.-]*["']?\s*[=:]\s*["']?)[^\s"'&,;)}\]]+""", re.I)


def add_secret(value):
    """Mask this exact value too (e.g. a key loaded into a dict instead of os.environ)."""
    if value and len(value) >= 4:
        _extra.add(value)


def redact(text):
    text = str(text)
    secrets = _extra | {os.environ.get(k) for k in KEY_ENVS}
    for s in sorted((s for s in secrets if s and len(s) >= 4), key=len, reverse=True):
        text = text.replace(s, MASK)
    text = _BEARER.sub(r"\g<1>" + MASK, text)
    return _ASSIGN.sub(r"\g<1>" + MASK, text)


class RedactFilter(logging.Filter):
    """Rewrites the record in place: message (args merged in), exception text, stack text."""

    def filter(self, record):
        record.msg, record.args = redact(record.getMessage()), None
        if record.exc_info and not record.exc_text:
            record.exc_text = "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


def _add(handler):
    if not any(isinstance(f, RedactFilter) for f in handler.filters):
        handler.addFilter(RedactFilter())


def _excepthook(kind, value, tb):
    sys.stderr.write(redact("".join(traceback.format_exception(kind, value, tb))))


def install(logger=None):
    """RedactFilter on every handler of `logger`, or of root, every named logger and the last-resort handler.
    Call after logging.basicConfig. Idempotent."""
    if logger is not None:
        loggers = [logger]
    else:
        loggers = [logging.getLogger()] + [l for l in logging.Logger.manager.loggerDict.values()
                                           if isinstance(l, logging.Logger)]
        if logging.lastResort is not None:
            _add(logging.lastResort)
        sys.excepthook = _excepthook
    for lg in loggers:
        for h in lg.handlers:
            _add(h)
