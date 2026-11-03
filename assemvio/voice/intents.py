"""parse(transcript) -> Intent: the fixed keyword grammar for what the worker says. No LLM.

    CHECK     the whole utterance is "check", "done" or "check it"
    REPEAT    the whole utterance is "repeat" or "say that again"
    CONFIRM   the whole utterance is "confirm" or "confirmed"
    DONE_TEACHING  the whole utterance is "done teaching": ends learn narration like Enter (PL-2); the frame
              loop ignores it anywhere else
    LEARN     the first word is "learn"; text = everything after it (the narration), as spoken
    QUESTION  the first word is what/why/how/where/which/is/does, or it ends with "?"; text = the transcript
    NONE      anything else

Matching is on words, not substrings, so "deck", "checkers" and "con firm" are NONE. Case and punctuation
are ignored: words are the runs of letters and digits, so "Check-it!" is ["check", "it"] and "What's" starts
with "what". Precedence is command, then LEARN, then QUESTION: "Done?" is CHECK, "Learn: is it blue?" is LEARN.
Both are proposals for the builder (CLAUDE.md: design calls are his), pinned by tests so a change is visible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Kind(str, Enum):
    CHECK = "CHECK"
    REPEAT = "REPEAT"
    CONFIRM = "CONFIRM"
    DONE_TEACHING = "DONE_TEACHING"
    LEARN = "LEARN"
    QUESTION = "QUESTION"
    NONE = "NONE"


@dataclass(frozen=True)
class Intent:
    kind: Kind
    text: str = ""   # LEARN: the narration; QUESTION: the transcript; otherwise ""


COMMANDS = {
    ("check",): Kind.CHECK,
    ("done",): Kind.CHECK,
    ("check", "it"): Kind.CHECK,
    ("repeat",): Kind.REPEAT,
    ("say", "that", "again"): Kind.REPEAT,
    ("confirm",): Kind.CONFIRM,
    ("confirmed",): Kind.CONFIRM,
    ("done", "teaching"): Kind.DONE_TEACHING,
}
QUESTION_WORDS = {"what", "why", "how", "where", "which", "is", "does"}

_WORD = re.compile(r"[a-z0-9]+")
# "learn" as the first word, then any spaces/punctuation, then the narration (kept as spoken).
# \b stops "learning"/"learned"; [\W_]* skips "Learn:" or "learn," before the narration.
_LEARN = re.compile(r"^[\W_]*learn\b[\W_]*(.*)$", re.IGNORECASE | re.DOTALL)
_QUESTION_MARKS = ("?", "？")   # ASCII and full-width


def words(transcript: str) -> tuple[str, ...]:
    return tuple(_WORD.findall(transcript.lower()))


def parse(transcript: str) -> Intent:
    if not isinstance(transcript, str):
        return Intent(Kind.NONE)
    text = transcript.strip()
    tokens = words(text)
    if not tokens:
        return Intent(Kind.NONE)
    if tokens in COMMANDS:
        return Intent(COMMANDS[tokens])
    if tokens[0] == "learn":
        match = _LEARN.match(text)
        return Intent(Kind.LEARN, match.group(1).strip() if match else "")
    if tokens[0] in QUESTION_WORDS or text.endswith(_QUESTION_MARKS):
        return Intent(Kind.QUESTION, text)
    return Intent(Kind.NONE)


# Strict grammar (--voice's default): outside narration the mic is open all shift, so a stray sentence must
# never do anything. Only three intents exist, and a command is a SHORT utterance: at most MAX_WORDS words,
# containing a command word. No REPEAT, CONFIRM or QUESTION by voice (the keys r, c and ? still work).
MAX_WORDS = 4
STRICT_CHECK = {"check", "checked", "czech", "chek"}
STRICT_LEARN = {"learn", "learning"}
_NON_WORD = re.compile(r"[^a-z0-9]+")


def parse_strict(transcript: str) -> Intent:
    """Lowercase, apostrophes dropped, other punctuation to spaces; then the first rule that fits wins:
    "done" (alone or as in "done teaching", "I'm done teaching") is DONE_TEACHING (the loop ignores it unless
    narrating), a learn word is LEARN (text is empty: the narration is what is said next), a check word is CHECK.
    More than MAX_WORDS words, or none of those words, is NONE. Never QUESTION."""
    if not isinstance(transcript, str):
        return Intent(Kind.NONE)
    tokens = _NON_WORD.sub(" ", transcript.lower().replace("'", "").replace("’", "")).split()
    if not tokens or len(tokens) > MAX_WORDS:
        return Intent(Kind.NONE)
    if "done" in tokens:
        return Intent(Kind.DONE_TEACHING)
    if STRICT_LEARN & set(tokens):
        return Intent(Kind.LEARN)
    if STRICT_CHECK & set(tokens):
        return Intent(Kind.CHECK)
    return Intent(Kind.NONE)
