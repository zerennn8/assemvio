"""PL-2: voice intents in the frame loop; "done teaching" ends learn narration like Enter. Fakes only."""
import unittest

import numpy as np

from assemvio.mentor import CHECKING_SHOWN, View
from assemvio.vision.mentor_view import run
from assemvio.voice.bridge import VoiceBridge
from tests import test_checking
from assemvio.voice.intents import Intent, Kind, parse

FRAME = np.zeros((8, 8, 3), np.uint8)


class InlineLane:
    """Stands in for the voice Worker lane: runs the submitted job at once."""

    def submit(self, name, fn):
        fn()


def make_inbox():
    return VoiceBridge(InlineLane())


class Gate:
    def __init__(self, ready=True):
        self.view = View(ready, "clear" if ready else "settling (0.0 s still)")

    def assess(self, frame):
        return self.view


class VoiceCheckTests(unittest.TestCase):
    setUp = test_checking.CheckingTests.setUp

    def test_voice_check_shows_checking_too(self):
        inbox = make_inbox()
        inbox.on_intent(parse("check it"), "check it", 0.0)
        mentor = self.mentor
        code = run(type("Cap", (), {"n": 0, "read": lambda s: (setattr(s, "n", s.n + 1), (s.n < 3, FRAME))[1]})(),
                   Gate(False), mentor, show=lambda img: None, key=lambda: -1, status=lambda: "", jobs=self.jobs,
                   voice=inbox)
        self.assertEqual(code, 1)
        self.assertEqual(mentor.message, CHECKING_SHOWN)
        self.assertTrue(mentor.wanted)


class FakeListener:
    """Stands in for voice.listener.Listener: calls on_intent(parse(text), text, t) as the real one does."""

    def __init__(self, on_intent):
        self.on_intent = on_intent

    def hear(self, text, t=0.0):
        self.on_intent(parse(text), text, t)


class FakeMentor:
    def __init__(self):
        self.keys, self.asked, self.message, self.status = [], [], "", ""

    def key(self, ch):
        self.keys.append(ch)

    def ask(self, q):
        self.asked.append(q)

    def frame(self, frame, view):
        pass


class FakeLearner:
    showing = question = None

    def __init__(self):
        self.narrations, self.cancelled = [], 0

    def start(self, frame, view):
        return True

    def finish(self, text):
        self.narrations.append(text)

    def cancel(self):
        self.cancelled += 1


class DoneTeachingTests(unittest.TestCase):
    def test_grammar(self):
        for text in ("done teaching", "Done teaching.", "done, teaching!"):
            self.assertEqual(parse(text), Intent(Kind.DONE_TEACHING), text)
        self.assertEqual(parse("done"), Intent(Kind.CHECK))                    # unchanged
        self.assertEqual(parse("learn done teaching").kind, Kind.LEARN)        # a narration, not the command
        self.assertEqual(parse("done teaching now").kind, Kind.NONE)           # whole utterance only

    def drive(self, script):
        """script[i]: a key code, or a phrase the fake listener hears before frame i+1's key is read."""
        inbox, mentor, learner, typed = make_inbox(), FakeMentor(), FakeLearner(), []
        listener = FakeListener(inbox.on_intent)
        steps = iter(script)

        def key():
            s = next(steps, ord("q"))
            if isinstance(s, str):
                listener.hear(s)
                return -1
            return s
        frames = iter(range(100))

        class Cap:
            def read(self):
                return next(frames, None) is not None, FRAME
        code = run(Cap(), Gate(), mentor, show=lambda img: None, key=key, status=lambda: "",
                   on_typing=typed.append, learner=learner, voice=inbox)
        return code, mentor, learner, typed

    def test_done_teaching_ends_the_narration_like_enter(self):
        code, mentor, learner, _ = self.drive([ord("L")] + [ord(c) for c in "red in 2"] + ["done teaching", -1,
                                                                                         ord("q")])
        self.assertEqual(code, 0)
        self.assertEqual(learner.narrations, ["red in 2"])
        self.assertEqual(mentor.keys, [])   # q after it was a command again: narration was over

    def test_done_teaching_anywhere_else_is_ignored(self):
        code, mentor, learner, typed = self.drive(["done teaching", -1, ord("?"), ord("h"), "done teaching", -1,
                                                   27, "done teaching", -1, ord("q")])
        self.assertEqual(code, 0)
        self.assertEqual((learner.narrations, mentor.keys, mentor.asked), ([], [], []))
        self.assertEqual(typed[-1], "h")    # the question being typed was left alone

    def test_voice_commands_reach_the_mentor_outside_typing(self):
        code, mentor, _, _ = self.drive(["check", -1, "say that again", -1, "confirmed", -1, ord("q")])
        self.assertEqual(mentor.keys, ["n", "r", "c"])


if __name__ == "__main__":
    unittest.main()
