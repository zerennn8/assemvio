"""Where the wire checker, the worker screen, voice and learn mode meet: each was built and tested on its own branch."""
import unittest
from dataclasses import replace
from unittest import mock

from assemvio import hardware, learn, wire_list
from assemvio.answer import NOT_SURE, guard
from assemvio.mentor import View
from assemvio.plan import allowed_colours
from assemvio.verifier import Verdict
from assemvio.vision import worker_view
from assemvio.voice.control import VoiceControl
from scripts.capture_set import BGR
from tests.test_mentor import look
from tests.test_override import Settling
from tests.test_pilot_pack import Bench

READY = View(True, "clear")
WITH_GREEN = ("red", "blue", "yellow", "green")


def loose(seen, *slots):
    low = 0.9 * hardware.SHAPE_MIN_SCORE
    return replace(seen, shape=replace(seen.shape, scores={s: low for s in slots}, loose=set(slots)))


def unknown(seen, *slots):
    return replace(seen, shape=replace(seen.shape, scores={s: 0.1 for s in slots}, unknown=set(slots)))


class ApprovedDoubtTests(Settling):
    """A lead settles the doubt they were shown, and only that one, with the checker's own loose and unknown marks."""
    ONE, BOTH = look(T2="red wire"), look(T2="red wire", T3="blue wire")

    def test_the_doubt_the_lead_saw_passes_as_theirs(self):
        for doubt in (loose, unknown):
            with self.subTest(doubt.__name__):
                self.unsure(*[doubt(self.ONE, "T2")] * 2)
                self.assertTrue(self.approve())
                row = self.saved()["steps"][0]
                self.assertEqual((row["result"], row["by"], row["lead_terminals"]), ("APPROVED", "lead", {"T2": "Maria"}))

    def test_another_doubt_later_ends_it(self):
        for first, later in ((loose, unknown), (unknown, loose)):
            with self.subTest(first.__name__):
                self.unsure(*[first(self.ONE, "T2")] * 2, later(self.BOTH, "T2"))
                self.approve()
                self.check()
                self.assertFalse(self.mentor.done)
                self.assertEqual((self.mentor.last.state, self.mentor.approved), ("UNSURE", {}))


class LooseWireTests(Bench):
    def test_the_screen_and_the_voice_say_the_same_about_a_loose_wire(self):
        self.start(loose(look(T2="red wire"), "T2"))
        self.check()
        state, title, detail = self.screen.card(READY)
        self.assertEqual((state, title), ("unsure", "Not pushed in"))
        self.assertIn("Push the wire at terminal 2 fully in.", detail)
        self.assertEqual(self.mentor.message, "Push the wire at terminal 2 fully in.")
        self.assertEqual(self.mentor.step.id, 1)   # not passed
        self.assertEqual(self.state(), "unsure")

    def test_the_lead_is_asked_if_it_is_pushed_in(self):
        self.start(loose(look(T2="red wire"), "T2"))
        self.check()
        self.screen.panel = mock.Mock(active=True, stage="decide", lead="Maria", verdict=self.mentor.last)
        self.assertIn("pushed fully in", self.screen.card(READY)[2])


class UnknownWireTests(Bench):
    def test_the_screen_and_the_voice_say_the_same_about_an_unknown_wire(self):
        seen = look(T2="red wire")
        self.start(replace(seen, shape=replace(seen.shape, scores={"T2": 0.1}, unknown={"T2"})))
        self.check()
        state, title, detail = self.screen.card(READY)
        self.assertEqual((state, title), ("unsure", "Unknown wire"))
        self.assertTrue(detail.startswith(self.mentor.message))
        self.assertIn("don't recognise the wire at terminal 2", detail)
        self.assertEqual((self.mentor.step.id, self.state()), (1, "unsure"))

    def test_a_stand_in_colour_is_never_offered(self):
        path = hardware.wire_model_json(hardware.CONFIG / "terminal_block_6.json")
        with mock.patch.object(hardware, "wire_model_json", lambda: path):
            self.assertEqual(allowed_colours(), WITH_GREEN)


class ColourTests(unittest.TestCase):
    def test_every_colour_that_can_be_taught_can_be_drawn_and_listed(self):
        for colour in BGR:
            self.assertIn(colour, worker_view.WIRE)
        self.assertEqual([wire_list._colour(c) for c in ("VT", "violet", "purple", "Gray", "GY")],
                         ["purple"] * 3 + ["grey"] * 2)

    def test_learn_mode_takes_every_colour_the_connector_can_check(self):
        with mock.patch.object(learn, "allowed_colours", lambda: WITH_GREEN):
            self.assertIn("red/blue/yellow/green", learn.question_for("T3", True))
            learner = learn.Learner(None, look=None, speak=lambda t: None)
            learner.observed, learner.unsure = {}, [("T3", True)]
            self.assertFalse(learner.answer("purple"))
            self.assertTrue(learner.answer("green"))
            self.assertEqual(learner.observed, {"T3": "green wire"})

    def test_so_does_a_spoken_answer(self):
        with mock.patch("assemvio.voice.control.allowed_colours", lambda: WITH_GREEN):
            said = VoiceControl(None, None, None).dictate
            self.assertEqual([said("", t, answering=True) for t in ("Green.", "purple", "none")], ["green", "", "none"])


class SpokenQuestionTests(unittest.TestCase):
    """"Question, is it right?" must not get a yes the camera check did not give."""

    def ctx(self, state):
        seen = {"T2": "blue wire"}
        return {"step": {"id": 1, "instruction": "", "place": {"T2": "red wire"}}, "expected": {"T2": "red wire"},
                "observed": {"camera": seen, "colour_check": seen}, "verdict": vars(Verdict(state))}

    def test_no_yes_without_a_pass(self):
        for text in ("Yes.", "Yes, it is.", "Yes, it is right.", "It looks good.", "That looks fine.", "You're all set.",
                     "Everything is OK.", "Yes, that is the right wire.", "Nothing is wrong.", "I see no mistakes."):
            for state in ("FAIL", "UNSURE", "UNKNOWN", "INCOMPLETE"):
                self.assertEqual(guard(text, self.ctx(state)), NOT_SURE, text)
            self.assertEqual(guard(text, self.ctx("PASS")), text)

    def test_directions_and_noes_stay(self):
        for text in ("It is on the right side of the block.", "Move it to the right.", "No, it is not right.",
                     "Yes, terminal 2 has the blue wire."):
            self.assertEqual(guard(text, self.ctx("FAIL")), text)


if __name__ == "__main__":
    unittest.main()
