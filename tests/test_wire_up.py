"""Wire-up: the event log hooks in mentor / learn / the demo loop, and voice intents driving the same handlers.

No camera, no API: perceive, the learn look and speech are fakes; the loop runs on a fake camera and keyboard.
"""
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from assemvio import events
from assemvio.board import Board
from assemvio.crosscheck import Look
from assemvio.events import read_events
from assemvio.jobs import Worker
from assemvio.learn import Learner
from assemvio.mentor import Mentor, View
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan
from assemvio.vision.mentor_view import run
from assemvio.voice.bridge import VoiceBridge
from assemvio.voice.intents import parse

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", BOARD)
ESC, ENTER = 27, 13


def look(**slots):
    """SAM and colour agree on these wires."""
    o = lambda: Observation({s: Seen(p, 90.0) for s, p in slots.items()}, set())
    return Look(o(), o())


class FakeCap:
    def __init__(self, frames=200):
        self.left = frames

    def read(self):
        self.left -= 1
        return (self.left >= 0), np.zeros((4, 4, 3), np.uint8)


class FakeGate:
    def assess(self, frame):
        return View(True, "clear")


class Session:
    """A real Mentor and Learner on fakes; keys is what the worker presses, one per frame (-1 = none)."""

    def __init__(self, tmp, looks, learned):
        self.looks, self.said = list(looks), []
        self.mentor = Mentor(PLAN, perceive=lambda frame: self.looks.pop(0), speak=self.said.append)
        self.learner = Learner(BOARD, look=lambda frame, prompts: learned, speak=self.mentor._out,
                               path=Path(tmp) / "plan_learned.json")

    def run(self, keys):
        script = iter(keys)
        self.mentor.start()
        return run(FakeCap(), FakeGate(), self.mentor, show=lambda img: None, key=lambda: next(script, -1),
                   status=lambda: "", learner=self.learner)


class EventHookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(events.configure, None)

    def test_start_session_writes_logs_session_jsonl(self):
        target = events.start_session(Path(self.tmp.name) / "logs", session_id="abc123")
        self.assertEqual(target.path, Path(self.tmp.name) / "logs" / "abc123.jsonl")
        events.log_event("key", 1, key="n")
        self.assertEqual([e["session_id"] for e in read_events(target.path)], ["abc123"])

    def test_a_session_of_pass_fail_learn_and_esc_logs_the_kinds_in_order(self):
        target = events.start_session(Path(self.tmp.name) / "logs")
        s = Session(self.tmp.name, [look(T2="red wire"), look(T2="red wire", T3="yellow wire")],
                    learned=look(T2="red wire", T3="blue wire"))
        keys = [ord("n"), -1, ord("n"), -1, ord("L"), ENTER, -1, ord("?"), ord("h"), ESC, ord("q")]
        self.assertEqual(s.run(keys), 0)
        got = read_events(target.path)
        self.assertEqual([e["kind"] for e in got if e["kind"] != "speak"],
                         ["key", "check", "verdict", "key", "check", "verdict", "learn", "cancel"])
        self.assertEqual([e["payload"]["state"] for e in got if e["kind"] == "verdict"], ["PASS", "FAIL"])
        self.assertEqual([e["step_id"] for e in got if e["kind"] in ("key", "check", "verdict")], [1, 1, 1, 2, 2, 2])
        self.assertEqual(got[0]["kind"], "speak")   # the first instruction is said before any key
        learn = next(e for e in got if e["kind"] == "learn")
        self.assertEqual((learn["step_id"], learn["payload"]), (None, {"steps": 2}))
        cancel = got[-1] if got[-1]["kind"] == "cancel" else next(e for e in got if e["kind"] == "cancel")
        self.assertEqual(cancel["payload"], {"what": "ask"})
        self.assertEqual(len({e["session_id"] for e in got}), 1)

    def test_nothing_is_written_without_configure(self):
        s = Session(self.tmp.name, [look(T2="red wire")], learned=look())
        s.run([ord("n"), -1, ord("q")])
        self.assertFalse((Path(self.tmp.name) / "logs").exists())


class FakeListener:
    """Stands in for voice.listener.Listener: says each transcript on its own thread, as on_intent(Intent,
    transcript, t_monotonic), like the real one's speechComplete. heard[i] is how long on_intent took."""

    def __init__(self, on_intent, transcripts):
        self.on_intent, self.transcripts, self.took = on_intent, list(transcripts), []

    def start(self):
        t = threading.Thread(target=self._run)
        t.start()
        t.join(5)
        return self

    def _run(self):
        for text in self.transcripts:
            t0 = time.monotonic()
            self.on_intent(parse(text), text, t0)
            self.took.append(time.monotonic() - t0)


class FakeMentor:
    def __init__(self):
        self.keys, self.asked, self.done, self.status, self.message = [], [], False, "", ""

    def key(self, ch):
        self.keys.append(ch)

    def ask(self, question):
        self.asked.append(question)

    def frame(self, frame, view):
        pass


class FakeLearner:
    showing, question = None, None

    def __init__(self):
        self.started, self.narrations = 0, []

    def start(self, frame, view):
        self.started += 1
        return True

    def finish(self, narration=None):
        self.narrations.append(narration)

    def cancel(self):
        pass


class VoiceWiringTests(unittest.TestCase):
    def setUp(self):
        self.lane = Worker(name="test-voice")
        self.addCleanup(self.lane.stop)
        self.voice = VoiceBridge(self.lane)

    def hear(self, *transcripts):
        ears = FakeListener(self.voice.on_intent, transcripts).start()
        self.assertTrue(self.lane.drain(5))
        return ears

    def drive(self, keys=(), learner=None, frames=40):
        mentor, script = FakeMentor(), iter(keys)
        code = run(FakeCap(frames), FakeGate(), mentor, show=lambda img: None, key=lambda: next(script, -1),
                   status=lambda: "", learner=learner, voice=self.voice)
        return code, mentor

    def test_spoken_commands_reach_the_same_handlers_as_keys(self):
        self.hear("check", "say that again", "confirmed", "deck", "why is it red?")
        code, mentor = self.drive()
        self.assertEqual(code, 1)   # the fake camera ran out; nothing spoken quits
        self.assertEqual(mentor.keys, ["n", "r", "c"])   # "deck" is NONE: nothing
        self.assertEqual(mentor.asked, ["why is it red?"])

    def test_no_key_from_waitkey_is_255_and_voice_still_fires(self):
        self.hear("check")
        _, mentor = self.drive([255] * 5)
        self.assertEqual(mentor.keys, ["n"])

    def test_keys_still_work_with_voice_on(self):
        self.hear("repeat")
        code, mentor = self.drive([ord("n"), -1, ord("q")])
        self.assertEqual(code, 0)
        self.assertEqual(mentor.keys, ["n", "r"])   # the key pressed first goes first; voice fills an idle frame

    def test_on_intent_never_waits_for_the_lane(self):
        gate = threading.Event()
        self.lane.submit("slow", gate.wait)   # a job holds the lane, like a 3 s call would
        ears = FakeListener(self.voice.on_intent, ["check", "repeat"]).start()
        gate.set()
        self.assertTrue(self.lane.drain(5))
        self.assertLess(max(ears.took), 0.05)
        _, mentor = self.drive()
        self.assertEqual(mentor.keys, ["n", "r"])

    def test_learn_narration_takes_the_transcript_and_a_spoken_check_is_text(self):
        learner = FakeLearner()
        self.hear("learn red into two", "check", "then blue into three")
        _, mentor = self.drive([-1] * 10 + [ENTER], learner=learner)
        self.assertEqual(learner.started, 1)
        self.assertEqual(mentor.keys, [])   # "check" went into the narration, not to the mentor
        self.assertEqual(learner.narrations, ["red into two check then blue into three"])

    def test_a_spoken_question_while_typing_one_is_text(self):
        self.hear("is it blue?")
        _, mentor = self.drive([ord("?"), ord("o"), ord("k")] + [-1] * 5 + [ENTER])
        self.assertEqual(mentor.asked, ["ok is it blue?"])

    def test_voice_is_off_by_default_in_the_demo(self):
        from scripts import mentor_demo
        self.assertFalse(mentor_demo.parser().parse_args([]).voice)
        self.assertTrue(mentor_demo.parser().parse_args(["--voice"]).voice)


if __name__ == "__main__":
    unittest.main()
