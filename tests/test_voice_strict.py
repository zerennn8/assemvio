"""Strict voice mode (--voice, default): outside narration only LEARN, DONE_TEACHING and CHECK exist.

Fake Listener only: no mic, no Voice, no Spark, no SAM."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from assemvio import events
from assemvio.events import read_events
from assemvio.jobs import Worker
from assemvio.mentor import View
from assemvio.vision import mentor_view
from assemvio.vision.mentor_view import render, run
from assemvio.voice.bridge import VoiceBridge
from assemvio.voice.intents import Kind, parse, parse_strict
from tests.test_wire_up import ENTER, FakeCap, FakeGate, FakeLearner, FakeMentor

CASES = [
    ("check", Kind.CHECK), ("Czech.", Kind.CHECK), ("chek", Kind.CHECK), ("checked", Kind.CHECK),
    ("let me check", Kind.CHECK), ("learn", Kind.LEARN), ("Learning.", Kind.LEARN),
    ("done", Kind.DONE_TEACHING), ("Done.", Kind.DONE_TEACHING), ("done teaching", Kind.DONE_TEACHING),
    ("I'm done teaching.", Kind.DONE_TEACHING),
    ("let me check how this works", Kind.NONE),   # 6 words
    ("here's how it works", Kind.NONE),
    ("what goes in terminal two?", Kind.NONE),   # never a QUESTION
    ("is it blue?", Kind.NONE), ("repeat", Kind.NONE), ("confirm", Kind.NONE), ("say that again", Kind.NONE),
    ("deck", Kind.NONE), ("checkers", Kind.NONE), ("", Kind.NONE), ("one two three four check", Kind.NONE),
]


class ParseStrictTests(unittest.TestCase):
    def test_cases(self):
        for text, kind in CASES:
            with self.subTest(text):
                self.assertEqual(parse_strict(text).kind, kind)

    def test_loose_parse_is_unchanged(self):
        self.assertEqual(parse("say that again").kind, Kind.REPEAT)
        self.assertEqual(parse("is it blue?").kind, Kind.QUESTION)
        self.assertEqual(parse("done").kind, Kind.CHECK)

    def test_non_text_is_none(self):
        self.assertEqual(parse_strict(None).kind, Kind.NONE)


class StrictLoopTests(unittest.TestCase):
    def setUp(self):
        self.lane = Worker(name="test-strict")
        self.addCleanup(self.lane.stop)
        self.voice = VoiceBridge(self.lane)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(events.configure, None)

    def hear(self, *texts):
        for t in texts:
            self.voice.on_intent(parse_strict(t), t, 0.0)
        self.assertTrue(self.lane.drain(5))

    def drive(self, keys=(), learner=None, frames=40, status_heard=None):
        mentor, script = FakeMentor(), iter(keys)
        run(FakeCap(frames), FakeGate(), mentor, show=lambda img: None, key=lambda: next(script, -1),
            status=lambda: "", learner=learner, voice=self.voice)
        return mentor

    def test_only_check_reaches_the_mentor_and_nothing_asks_spark(self):
        self.hear("check", "why is it red?", "repeat", "confirm", "let me check how this works")
        mentor = self.drive()
        self.assertEqual(mentor.keys, ["n"])
        self.assertEqual(mentor.asked, [])

    def test_done_alone_is_ignored_outside_narration_and_ends_it_inside(self):
        learner = FakeLearner()
        self.hear("done", "learn", "red into two", "then blue into three", "done")
        mentor = self.drive([-1] * 12, learner=learner)
        self.assertEqual(mentor.keys, [])
        self.assertEqual(learner.started, 1)
        self.assertEqual(learner.narrations, ["red into two then blue into three"])

    def test_narration_text_is_free_speech_in_strict_mode(self):
        learner = FakeLearner()
        self.hear("learn", "let me check how this works")   # 6 words: text, not a command
        self.drive([-1] * 8 + [ENTER], learner=learner)
        self.assertEqual(learner.narrations, ["let me check how this works"])

    def test_every_utterance_is_logged_with_its_intent(self):
        target = events.start_session(Path(self.tmp.name) / "logs")
        self.hear("check", "what is this?")
        self.drive()
        heard = [e["payload"] for e in read_events(target.path) if e["payload"].get("source") == "voice"]
        self.assertEqual([(h["text"], h["intent"]) for h in heard], [("check", "CHECK"), ("what is this?", "ignored")])

    def test_the_status_bar_gets_the_last_transcript_and_its_intent(self):
        self.hear("check", "hello there")
        with mock.patch.object(mentor_view, "render", wraps=render) as spy:
            self.drive()
        shown = [c.kwargs.get("heard") for c in spy.call_args_list]
        self.assertIn('heard: "check" -> CHECK', shown)
        self.assertEqual(shown[-1], 'heard: "hello there" -> ignored')

    def test_render_draws_the_heard_line(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        plain = render(frame, View(True, "clear"), FakeMentor(), lambda: "")
        said = render(frame, View(True, "clear"), FakeMentor(), lambda: "", heard='heard: "check" -> CHECK')
        self.assertFalse(np.array_equal(plain, said))


class DemoFlagTests(unittest.TestCase):
    def test_strict_is_the_default_with_voice_and_loose_restores_the_old_grammar(self):
        from scripts import mentor_demo
        p = mentor_demo.parser()
        self.assertTrue(p.parse_args(["--voice-loose"]).voice_loose)
        self.assertFalse(p.parse_args(["--voice"]).voice_loose)
        self.assertIs(mentor_demo.voice_parser(p.parse_args(["--voice"])), parse_strict)
        self.assertIs(mentor_demo.voice_parser(p.parse_args(["--voice", "--voice-loose"])), parse)


if __name__ == "__main__":
    unittest.main()
