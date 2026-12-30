"""What the worker said -> a command, or None. Whole phrases only.

A bench is noisy and other people talk at it, so nothing here looks for a word inside a sentence: "check it" is a
command, "did you check it yesterday" is not. A question has to start with the word "question".

No phrase passes a step. CHECK asks the camera to look; the camera check still decides. CONFIRM exists only so the
worker can be told that a step the camera can't see is confirmed with a key (control.py): a misheard word there
would pass a step with nothing behind it.
"""
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

CHECK, REPEAT, NEXT_UNIT, CANCEL, MIC_OFF, CONFIRM, ASK = (
    "check", "repeat", "next unit", "cancel", "mic off", "confirm", "ask")

PHRASES = {
    CHECK: ("check", "check it", "check this", "check that", "check again", "check it again", "check step",
            "check the step", "check my work", "done", "step done", "its done", "next step"),
    REPEAT: ("repeat", "repeat that", "repeat it", "say again", "say it again", "say that again"),
    NEXT_UNIT: ("next unit", "start next unit", "start the next unit"),
    CANCEL: ("cancel", "cancel that", "never mind", "nevermind"),
    MIC_OFF: ("stop listening", "microphone off", "mic off"),
    CONFIRM: ("confirm", "confirmed", "i confirm"),
}
_KIND = {phrase: kind for kind, phrases in PHRASES.items() for phrase in phrases}
POLITE = {"ok", "okay", "please", "um", "uh", "hey"}   # dropped at either end


@dataclass(frozen=True)
class Command:
    kind: str
    question: str = ""   # ASK only; empty: the worker said just "question", so the next thing they say is it


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("\u2019", ""))


def parse(text):
    """The Command this whole utterance is, or None."""
    heard = words(text)
    while heard and heard[0] in POLITE:
        heard = heard[1:]
    while heard and heard[-1] in POLITE:
        heard = heard[:-1]
    kind = _KIND.get(" ".join(heard))
    if kind is not None:
        return Command(kind)
    if heard and _is_question(heard[0]):
        return Command(ASK, re.split(rf"\b{heard[0]}\b[\s,.:;!?-]*", text, maxsplit=1, flags=re.IGNORECASE)[1].strip())
    return None


def _is_question(word):
    """The recognizer drops letters from this one ("Quion", "Qestion"). A question can't change a verdict, so a near
    miss is safe to take; "quick" and "quiet" are not near enough."""
    return word[0] == "q" and SequenceMatcher(None, word, "question").ratio() >= 0.6
