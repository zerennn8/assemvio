"""Strict voice mode (--voice, default): outside narration only LEARN, DONE_TEACHING and CHECK exist.

Fake Listener only: no mic, no Voice, no Spark, no SAM."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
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
        self.assertEqual([(h["text"], h["intent"]) for h in heard], [("check", "CHECK"), ("(3 words)", "ignored")])

    def test_the_status_bar_gets_the_last_transcript_and_its_intent(self):
        self.hear("check", "hello there")
        with mock.patch.object(mentor_view, "render", wraps=render) as spy:
            self.drive()
        shown = [c.kwargs.get("heard") for c in spy.call_args_list]
        self.assertIn('heard: "check" -> CHECK', shown)
        self.assertEqual(shown[-1], "heard: ignored (2 words)")

    def test_render_draws_the_heard_line(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        plain = render(frame, View(True, "clear"), FakeMentor(), lambda: "")
        said = render(frame, View(True, "clear"), FakeMentor(), lambda: "", heard='heard: "check" -> CHECK')
        self.assertFalse(np.array_equal(plain, said))


class PrivacyTests(StrictLoopTests):
    """An utterance that maps to NONE is never stored or printed as text: only "ignored (N words)"."""
    SECRET = "my password is hunter two"

    def drive_logged(self, *texts, **kw):
        target = events.start_session(Path(self.tmp.name) / "logs")
        self.hear(*texts)
        with self.assertLogs("assemvio.mentor", "INFO") as console:
            self.drive(**kw)
        return target.path, chr(10).join(console.output)

    def test_an_ignored_utterance_is_in_neither_the_console_nor_the_log_as_text(self):
        path, console = self.drive_logged("check", self.SECRET)
        self.assertNotIn("hunter", console)
        self.assertNotIn("hunter", path.read_text())
        self.assertIn("ignored (5 words)", console)
        voice = [e["payload"] for e in read_events(path) if e["payload"].get("source") == "voice"]
        self.assertEqual([(v["text"], v["intent"]) for v in voice], [("check", "CHECK"), ("(5 words)", "ignored")])

    def test_commands_are_logged_with_their_text(self):
        path, console = self.drive_logged("Czech.")
        self.assertIn("Czech.", console)
        self.assertEqual([e["payload"]["text"] for e in read_events(path) if e["payload"].get("source") == "voice"],
                         ["Czech."])

    def test_narration_text_is_unchanged(self):
        path, console = self.drive_logged("learn", "red into two", learner=FakeLearner(), frames=12)
        voice = [e["payload"] for e in read_events(path) if e["payload"].get("source") == "voice"]
        self.assertEqual([(v["text"], v["intent"]) for v in voice], [("learn", "LEARN"), ("red into two", "text")])
        self.assertIn("red into two", console)

    def test_loose_mode_keeps_the_text(self):
        target = events.start_session(Path(self.tmp.name) / "logs")
        self.hear("hello there")
        mentor, script = FakeMentor(), iter(())
        run(FakeCap(10), FakeGate(), mentor, show=lambda img: None, key=lambda: -1, status=lambda: "",
            voice=self.voice, scrub_ignored=False)
        self.assertEqual([e["payload"]["text"] for e in read_events(target.path)
                          if e["payload"].get("source") == "voice"], ["hello there"])


class ListenerPrivacyTests(unittest.TestCase):
    def listen(self, private_none):
        from tests.test_listener import ListenerTestCase, FakeMic, FakeTranscribe
        case = ListenerTestCase()
        case.setUp()
        fake = FakeTranscribe(["my password is hunter two", "Czech."])
        lst = case.make(fake, FakeMic("..sssss..ss...", go=fake.connected), parse=parse_strict,
                        private_none=private_none)
        with self.assertLogs("assemvio.voice", "INFO") as out:
            lst.start()
            case.assertTrue(case.wait_for(2))
            lst.stop()
        return chr(10).join(out.output)

    def test_a_none_transcript_is_not_printed_in_strict_mode(self):
        text = self.listen(True)
        self.assertNotIn("hunter", text)
        self.assertIn("ignored (5 words)", text)
        self.assertIn("Czech.", text)   # a command is printed as before

    def test_it_is_printed_when_not_private(self):
        self.assertIn("hunter", self.listen(False))


class ScrubLogsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def line(self, kind="key", **payload):
        return json.dumps({"t_wall": "2026-11-02T10:00:00.000", "t_monotonic": 1.0, "session_id": "s",
                           "step_id": 1, "kind": kind, "payload": payload})

    def test_ignored_text_becomes_a_word_count_and_everything_else_is_untouched(self):
        from scripts import scrub_logs
        old = [self.line(source="voice", text="my password is hunter two", intent="ignored"),
               self.line(source="voice", text="Czech.", intent="CHECK"),
               self.line(source="voice", text="red into two", intent="text"),
               self.line("speak", text="Red wire into terminal 2."),
               "this line is not json",
               self.line(source="voice", text="  one   two ", intent="ignored")]
        (self.dir / "a.jsonl").write_text(chr(10).join(old) + chr(10))
        (self.dir / "b.jsonl").write_text(self.line(source="voice", text="hello", intent="ignored") + chr(10))
        (self.dir / "notes.txt").write_text("hello")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(scrub_logs.main(["scrub_logs.py", str(self.dir)]), 0)
        self.assertIn("scrubbed 3", out.getvalue())
        lines = (self.dir / "a.jsonl").read_text().splitlines()
        texts = [json.loads(l)["payload"].get("text") if l.startswith("{") else l for l in lines]
        self.assertEqual(texts, ["(5 words)", "Czech.", "red into two", "Red wire into terminal 2.",
                                 "this line is not json", "(2 words)"])
        self.assertEqual(json.loads((self.dir / "b.jsonl").read_text())["payload"]["text"], "(1 words)")
        self.assertNotIn("hunter", (self.dir / "a.jsonl").read_text())
        self.assertEqual((self.dir / "notes.txt").read_text(), "hello")

    def test_a_second_run_scrubs_nothing(self):
        from scripts import scrub_logs
        (self.dir / "a.jsonl").write_text(self.line(source="voice", text="hi there", intent="ignored") + chr(10))
        with redirect_stdout(io.StringIO()):
            scrub_logs.main(["x", str(self.dir)])
        out = io.StringIO()
        with redirect_stdout(out):
            scrub_logs.main(["x", str(self.dir)])
        self.assertIn("scrubbed 0", out.getvalue())

    def test_a_missing_folder_is_exit_2(self):
        from scripts import scrub_logs
        with redirect_stdout(io.StringIO()):
            self.assertEqual(scrub_logs.main(["x", str(self.dir / "nope")]), 2)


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
