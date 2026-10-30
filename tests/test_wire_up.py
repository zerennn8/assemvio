"""Wire-up: the event log hooks in mentor / learn / the demo loop, and voice intents driving the same handlers.

No camera, no API: perceive, the learn look and speech are fakes; the loop runs on a fake camera and keyboard.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from assemvio import events
from assemvio.board import Board
from assemvio.crosscheck import Look
from assemvio.events import read_events
from assemvio.learn import Learner
from assemvio.mentor import Mentor, View
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan
from assemvio.vision.mentor_view import run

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


if __name__ == "__main__":
    unittest.main()
