"""Heard words -> what the keys do. Runs on the camera thread, called by vision/mentor_view.run.

A spoken command goes through Mentor.key like the key it stands for, so voice can do nothing a key can't. It can do
less, on purpose:
  - it never confirms a step the camera can't check (key C), because a misheard word would then pass the step;
  - it never quits, starts learn mode, or sends what is in the typing box: speech fills the box and Enter sends it.

What people say near the bench is not kept: the event log gets the command, or only a word count when it wasn't one.
"""
import re
import time

from ..events import log_event
from . import commands, ears

ASK_S = 12.0     # after "question" on its own, how long the next thing said is taken as the question
SHOW_S = 3.0     # how long "Heard" stays on the screen
SHORT = 4        # an utterance this short was probably meant as a command: say it wasn't understood
COLOURS = ("red", "blue", "yellow", "none")   # learn.Learner.answer's words


def say_check(text):
    """The app's own words with "press N" (and U) turned into what to say."""
    def swap(match):
        say = "Say" if match.group(1) == "P" else "say"
        return f'{say} "check"' if match.group(2) in "nN" else f'{say} "next unit"'
    return re.sub(r"\b([Pp])ress ([nNuU])\b", swap, text)


class VoiceControl:
    def __init__(self, listener, mentor, next_unit, clock=time.monotonic):
        self.ears, self.mentor, self.next_unit, self.clock = listener, mentor, next_unit, clock
        self._asking_until = 0.0
        self._shown, self._shown_until = "", 0.0

    # ---------------------------------------------------------------- state

    @property
    def listening(self):
        return self.ears.on and self.ears.state in (ears.LISTENING, ears.HEARING)

    @property
    def asking(self):
        return self.clock() < self._asking_until

    def status(self):
        """One short line for the screen."""
        if self.ears.state == ears.OFF or not self.ears.on:
            return "Microphone off. M turns it on."
        if self.ears.state == ears.NO_MIC:
            return "No microphone found."
        if self.ears.state == ears.FAILED:
            return "Voice isn't working. Use the keys."
        if self.ears.state == ears.LOADING:
            return "Voice is starting."
        if self.clock() < self._shown_until:
            return self._shown
        if self.asking:
            return "Ask your question."
        return "Hearing you." if self.ears.state == ears.HEARING else "Listening."

    def toggle(self):
        self._asking_until = 0.0
        self.ears.switch(not self.ears.on)

    def _show(self, text):
        self._shown, self._shown_until = text, self.clock() + SHOW_S

    # ---------------------------------------------------------------- heard

    def heard(self):
        return self.ears.heard()

    def dictate(self, typing, text, answering=False):
        """What the typing box holds after this was said. answering: learn mode asked for a wire's colour, so
        only one of its answers is taken, and it replaces what was there."""
        if answering:
            said = commands.words(text)
            return said[0] if len(said) == 1 and said[0] in COLOURS else typing
        return f"{typing.rstrip()} {text}".strip()

    def command(self, text, lost=False):
        """Do what was said. lost: the camera is gone, so there is nothing to check."""
        found, asking = commands.parse(text), self.asking
        self._asking_until = 0.0
        if found is None and asking:
            found = commands.Command(commands.ASK, text)
        step = self.mentor.step.id
        if found is None:
            n = len(commands.words(text))
            log_event("heard", step, intent="ignored", text=f"({n} words)")
            if n <= SHORT:
                self._show("Heard something, but not a command.")
            return
        log_event("heard", step, intent=found.kind)
        self._show(f"Heard: {found.kind}")
        getattr(self, "_" + found.kind.replace(" ", "_"))(found, lost)

    def _check(self, found, lost):
        m = self.mentor
        if m.done:
            m._out("This unit is finished.")
        elif not lost and not (m.wanted or m.pending is not None or m.voting is not None):
            m.key("n")

    def _repeat(self, found, lost):
        self.mentor.key("r")

    def _confirm(self, found, lost):
        self.mentor._out("Press C to confirm." if self.mentor.step.verification == "human" and not self.mentor.done
                         else "This step is checked by the camera.")

    def _next_unit(self, found, lost):
        self.next_unit()

    def _cancel(self, found, lost):
        self.mentor.cancel()

    def _mic_off(self, found, lost):
        self.ears.switch(False)
        self.mentor._out("Microphone off.")

    def _ask(self, found, lost):
        if found.question:
            self.mentor.ask(found.question)
        else:
            self._asking_until = self.clock() + ASK_S
