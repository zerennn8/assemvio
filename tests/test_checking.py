"""PL-1: "Checking…" on screen and "Checking." said the moment n is pressed. Fakes only."""
import threading
import unittest
from pathlib import Path

import numpy as np

from assemvio.board import Board
from assemvio.crosscheck import Look
from assemvio.jobs import Worker
from assemvio.mentor import CHECKING_SAID, CHECKING_SHOWN, Mentor, View
from assemvio.observe import Observation
from assemvio.plan import Plan
from assemvio.vision.mentor_view import run

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", BOARD)
FRAME = np.zeros((8, 8, 3), np.uint8)
EMPTY = Look(Observation({}, set()), Observation({}, set()))


class Gate:
    def __init__(self, ready=True):
        self.view = View(ready, "clear" if ready else "settling (0.0 s still)")

    def assess(self, frame):
        return self.view


class CheckingTests(unittest.TestCase):
    def setUp(self):
        self.jobs, self.speech = Worker(), Worker(name="test-speech")
        self.addCleanup(self.jobs.stop)
        self.addCleanup(self.speech.stop)
        self.hold = threading.Event()
        self.addCleanup(self.hold.set)
        self.said = []

        def shape(frame):
            self.hold.wait(3.0)   # the fake 3 s shape check
            return EMPTY
        self.mentor = Mentor(PLAN, perceive=shape, speak=self.said.append, jobs=self.jobs, speech=self.speech)
        self.mentor.start()

    def drive(self, keys, ready=True, release_at=None, frames=40):
        """keys[i] is read after frame i. messages[i]: mentor.message as frame i is read (before keys[i])."""
        messages, script = [], iter(keys)
        mentor, hold, jobs = self.mentor, self.hold, self.jobs

        class Cap:
            n = 0

            def read(self):
                self.n += 1
                if self.n == release_at:
                    hold.set()
                    jobs.drain(4.0)
                messages.append(mentor.message)
                return self.n < frames, FRAME
        code = run(Cap(), Gate(ready), mentor, show=lambda img: None, key=lambda: next(script, -1),
                   status=lambda: "", jobs=self.jobs)
        return code, messages

    def test_checking_is_shown_on_the_next_frame_and_replaced_by_the_verdict(self):
        code, messages = self.drive([-1, ord("n")] + [-1] * 30, release_at=10)
        self.assertEqual(messages[2], CHECKING_SHOWN)        # frame right after the n press
        self.assertEqual(messages[2:9], [CHECKING_SHOWN] * 7)   # held while the 3 s shape check runs
        self.speech.drain(2.0)
        # said once: alone, or joined to the instruction if the speech thread had not started that yet (mentor._out)
        self.assertEqual(" ".join(self.said).count(CHECKING_SAID), 1)
        self.assertEqual(self.mentor.message, "Terminal 2 is empty: add red wire.")
        self.assertNotIn(CHECKING_SHOWN, messages[11:])

    def test_checking_is_at_most_8_words(self):
        self.assertLessEqual(len(CHECKING_SAID.split()), 8)

    def test_esc_cancels_a_running_check_and_clears_checking(self):
        code, messages = self.drive([-1, ord("n"), -1, 27, -1, ord("q")])
        self.assertEqual(code, 0)
        self.assertEqual(messages[3], CHECKING_SHOWN)
        self.assertEqual(messages[4], "")
        self.assertIsNone(self.mentor.pending)

    def test_esc_cancels_a_check_still_waiting_for_a_clear_view(self):
        code, messages = self.drive([-1, ord("n"), 27, -1, ord("q")], ready=False)
        self.assertEqual(code, 0)                 # Esc cancelled the wait, q quit
        self.assertEqual(messages[3], "")
        self.assertFalse(self.mentor.wanted)
