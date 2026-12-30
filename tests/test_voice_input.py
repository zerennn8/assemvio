"""Voice input: phrases, utterances cut from sound, the microphone thread, and what a heard phrase may do.

No microphone and no speech model: the detector, the recognizer and the device are fakes. scripts/voice_check.py
is the same path on a real microphone.
"""
import io
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from assemvio import events
from assemvio.vision import mentor_view
from assemvio.vision.worker_view import H, W
from assemvio.voice import commands, control, ears, match, models
from assemvio.voice.commands import parse
from assemvio.voice.control import VoiceControl, say_check
from assemvio.voice.ears import BLOCK, END_BLOCKS, MAX_BLOCKS, Ears, Utterances
from tests.test_mentor import look
from tests.test_mentor_demo import FakeCap, FakeGate
from tests.test_pilot_pack import FRAME, HUMAN, READY, STEPS, Bench

RIGHT = look(T2="red wire")
BOTH = look(T2="red wire", T3="blue wire")


class PhraseTests(unittest.TestCase):
    def test_commands(self):
        for text, kind in (("Check it.", "check"), ("OK, check.", "check"), ("It's done!", "check"),
                           ("Say that again, please.", "repeat"), ("Next unit", "next unit"),
                           ("Never mind.", "cancel"), ("Stop listening.", "mic off"), ("Confirm.", "confirm")):
            with self.subTest(text=text):
                self.assertEqual(parse(text).kind, kind)

    def test_a_command_inside_a_sentence_is_not_a_command(self):
        for text in ("Did you check it yesterday?", "I'm done with lunch.", "The next unit goes to paint.",
                     "I have a question about payroll.", "Check the truck.", "Don't check it.", "Not done", "", "...", "please"):
            with self.subTest(text=text):
                self.assertIsNone(parse(text))

    def test_question(self):
        self.assertEqual(parse("Question. Why is terminal three wrong?").question, "Why is terminal three wrong?")
        self.assertEqual(parse("Okay, question: is it red?").question, "is it red?")
        self.assertEqual((parse("Question.").kind, parse("Question.").question), ("ask", ""))

    def test_a_badly_spelled_question(self):
        self.assertEqual(parse("Quion. Why is terminal three wrong?").question, "Why is terminal three wrong?")
        self.assertIsNone(parse("Quick, hand me that."))
        self.assertIsNone(parse("Quiet, please."))

    def test_no_phrase_means_two_things(self):
        phrases = [p for ps in commands.PHRASES.values() for p in ps]
        self.assertEqual(len(phrases), len(set(phrases)))


class MatchTests(unittest.TestCase):
    """A made-up vocabulary: each frame says how likely each token is."""
    VOCAB = ["\u2581ch", "eck", "\u2581can", "cel", "\u2581Ch", "il", ".", "\u2581it", "<blk>"]

    def hear(self, *frames):
        """frames: {token: probability}; what is left is spread over the rest."""
        rows = []
        for f in frames:
            rest = (1 - sum(f.values())) / (len(self.VOCAB) - len(f))
            rows.append([np.log(f.get(t, rest)) for t in self.VOCAB])
        blank = len(self.VOCAB) - 1
        table = [match.Phrase(p, k, self.VOCAB, blank) for p, k in (("check", "check"), ("check it", "check"),
                                                                    ("cancel", "cancel"))]
        return match.match(np.array(rows), table)

    def test_a_bad_ending_is_forgiven(self):
        self.assertEqual(self.hear({"\u2581can": .9}, {"<blk>": .9}, {"il": .6, "cel": .3}, {".": .9}), "cancel")

    def test_capitals_repeats_and_blanks(self):
        self.assertEqual(self.hear({"<blk>": .9}, {"\u2581Ch": .9}, {"\u2581Ch": .9}, {"eck": .9}, {"<blk>": .9}), "check")
        self.assertEqual(self.hear({"\u2581ch": .9}, {"eck": .9}, {"\u2581it": .9}, {".": .9}), "check it")

    def test_another_word_is_not_a_command(self):
        sure = .9999
        self.assertIsNone(self.hear({"\u2581can": sure}, {"il": sure}, {"\u2581it": sure}))
        self.assertIsNone(self.hear({"\u2581ch": sure}, {"eck": sure}, {"\u2581can": sure}))   # one word too many

    def test_torn_between_two_meanings_is_neither(self):
        self.assertIsNone(self.hear({"\u2581ch": .45, "\u2581can": .45}, {"eck": .45, "cel": .45}))


class FakeVad:
    """The block's first sample is its probability of speech."""
    resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, block):
        return float(block[0])


def block(p):
    return np.full(BLOCK, p, np.float32)


def feed(utterances, *runs):
    out = []
    for p, n in runs:
        out += [a for a in (utterances.feed(block(p)) for _ in range(n)) if a is not None]
    return out


class UtteranceTests(unittest.TestCase):
    def test_speech_then_quiet_is_one_utterance_with_its_start(self):
        got = feed(Utterances(FakeVad()), (0, 20), (1, 10), (0, END_BLOCKS + 5))
        self.assertEqual(len(got), 1)
        self.assertEqual(len(got[0]), (8 + 10 + END_BLOCKS) * BLOCK)   # 10 blocks kept from before, 2 of them speech

    def test_one_loud_block_is_not_speech(self):
        self.assertEqual(feed(Utterances(FakeVad()), (0, 5), (1, 1), (0, 40)), [])

    def test_a_short_pause_does_not_split_it(self):
        self.assertEqual(len(feed(Utterances(FakeVad()), (1, 10), (0, END_BLOCKS - 1), (1, 10), (0, END_BLOCKS))), 1)

    def test_people_further_away_do_not_keep_it_open_or_stay_on_its_front(self):
        class Always(FakeVad):
            def __call__(self, block):
                return 1.0
        got = feed(Utterances(Always()), (.1, 60), (1, 10), (.1, END_BLOCKS))
        self.assertEqual([len(a) // BLOCK for a in got], [10 + 10 + END_BLOCKS])

    def test_endless_speech_is_handed_over_in_pieces(self):
        self.assertGreaterEqual(len(feed(Utterances(FakeVad()), (1, 2 * MAX_BLOCKS + 5))), 2)


class Stream:
    closed = False

    def close(self):
        self.closed = True


class EarsTests(unittest.TestCase):
    def ears(self, mic=None, load=None, **kw):
        self.streams, self.push, self.muted = [], None, False

        def opened(on_block):
            self.push = on_block
            self.streams.append(Stream())
            return self.streams[-1]
        e = Ears(load or (lambda: lambda audio: f"{len(audio) // BLOCK} blocks"), FakeVad, mic=mic or opened,
                 muted=lambda: self.muted, **{"retry_s": 0.01, "stall_s": 5, **kw})
        self.addCleanup(e.stop)
        e.start()
        return e

    def until(self, condition):
        end = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), end, "timed out")
            time.sleep(0.002)

    def play(self, *runs):
        for p, n in runs:
            for _ in range(n):
                self.push(block(p))

    def next_text(self, e):
        got = []
        self.until(lambda: got.extend(e.heard()) or got)
        return got

    def test_hears_an_utterance(self):
        e = self.ears()
        self.until(lambda: e.state == ears.LISTENING)
        self.play((1, 10), (0, END_BLOCKS))
        self.assertEqual(self.next_text(e), [f"{10 + END_BLOCKS} blocks"])

    def test_its_own_voice_and_what_it_talks_over_are_thrown_away(self):
        e = self.ears()
        self.until(lambda: e.state == ears.LISTENING)
        self.play((1, 10))
        self.muted = True
        self.play((1, 30))
        self.muted = False
        self.play((0, END_BLOCKS + 5), (1, 3), (0, END_BLOCKS))   # only this last one is the worker
        self.assertEqual(self.next_text(e), [f"{10 - 2 + 3 + END_BLOCKS} blocks"])

    def test_off_closes_the_microphone_and_drops_what_was_heard(self):
        e = self.ears()
        self.until(lambda: e.state == ears.LISTENING)
        self.play((1, 10), (0, END_BLOCKS))
        self.until(lambda: not e._texts.empty())
        e.switch(False)
        self.assertEqual(e.heard(), [])
        self.play((0, 1))
        self.until(lambda: self.streams[0].closed and e.state == ears.OFF)
        e.switch(True)
        self.until(lambda: len(self.streams) == 2 and e.state == ears.LISTENING)
        self.assertEqual(e.heard(), [])

    def test_no_microphone_is_said_and_tried_again(self):
        tries = []

        def mic(on_block):
            tries.append(1)
            if len(tries) < 3:
                raise OSError("no input device")
            return Stream()
        e = self.ears(mic=mic)
        self.until(lambda: e.state == ears.LISTENING)
        self.assertEqual(len(tries), 3)

    def test_an_unplugged_microphone_is_opened_again(self):
        e = self.ears(stall_s=0.02)
        self.until(lambda: len(self.streams) >= 2)
        self.assertTrue(self.streams[0].closed)

    def test_a_model_that_wont_load_leaves_the_keys_working(self):
        def load():
            raise RuntimeError("bad file")
        with self.assertLogs("assemvio.voice", "ERROR"):
            e = self.ears(load=load)
            self.until(lambda: e.state == ears.FAILED)
        self.assertEqual(e.heard(), [])

    def test_a_recognizer_error_does_not_end_the_listening(self):
        def load():
            calls = []

            def recognize(audio):
                calls.append(1)
                if len(calls) == 2:   # 1 is the warm-up
                    raise RuntimeError("once")
                return "check"
            return recognize
        with self.assertLogs("assemvio.voice", "ERROR"):
            e = self.ears(load=load)
            self.until(lambda: e.state == ears.LISTENING)
            self.play((1, 5), (0, END_BLOCKS))
            self.until(lambda: len(self.streams) == 2 and e.state == ears.LISTENING)
        self.play((1, 5), (0, END_BLOCKS))
        self.assertEqual(self.next_text(e), ["check"])


class FakeEars:
    def __init__(self):
        self.on, self.state, self.queue = True, ears.LISTENING, []

    def heard(self):
        out, self.queue = self.queue, []
        return out

    def switch(self, on):
        self.on, self.state = on, ears.LISTENING if on else ears.OFF


class ControlTests(Bench):
    def begin(self, *looks, steps=STEPS):
        self.start(*looks, steps=steps)
        self.said, self.asked, self.units = [], [], []
        self.mentor.speak = self.said.append
        self.mentor.ask = self.asked.append
        self.voice = self.screen.voice = VoiceControl(FakeEars(), self.mentor, lambda: self.units.append(1),
                                                      clock=lambda: self.now)

    def say(self, text, look_now=True):
        self.voice.command(text)
        if look_now:
            self.mentor.frame(FRAME, READY)

    def test_check_asks_the_camera_and_the_camera_decides(self):
        self.begin(look(T3="red wire"), RIGHT)
        self.say("Check it.")
        self.assertEqual((self.mentor.k, self.mentor.last.state), (0, "FAIL"))
        self.say("Check it.")
        self.assertEqual(self.mentor.k, 1)

    def test_no_phrase_passes_a_step_without_the_camera(self):
        every = [p for ps in commands.PHRASES.values() for p in ps] + ["pass", "skip", "approve", "question"]
        for steps in (STEPS, [{**HUMAN, "id": 1}, {**STEPS[0], "id": 2}]):
            self.begin(steps=steps)
            for phrase in every:
                with self.subTest(phrase=phrase, step=steps[0]["verification"]):
                    self.voice.command(phrase)
                    self.assertEqual((self.mentor.k, self.mentor.done), (0, False))

    def test_confirming_by_voice_says_which_key(self):
        self.begin(steps=[HUMAN])
        self.voice.command("Confirm.")
        self.assertEqual(self.said, ["Press C to confirm."])
        self.assertFalse(self.mentor.done)

    def test_check_again_while_checking_is_ignored(self):
        self.begin()
        self.voice.command("check")
        with mock.patch.object(self.mentor, "key") as key:
            self.voice.command("check")
        key.assert_not_called()

    def test_check_while_the_camera_is_lost_does_not_wait_for_it(self):
        self.begin()
        self.voice.command("check", lost=True)
        self.assertFalse(self.mentor.wanted)

    def test_cancel(self):
        self.begin()
        self.voice.command("check")
        self.voice.command("never mind")
        self.assertFalse(self.mentor.wanted)

    def test_after_the_unit_is_finished(self):
        self.begin(BOTH)
        self.say("check")
        self.assertTrue(self.mentor.done)
        self.said.clear()
        self.voice.command("check")
        self.voice.command("next unit")
        self.assertEqual((self.said, self.units), (["This unit is finished."], [1]))

    def test_question_in_one_breath_or_two(self):
        self.begin()
        self.voice.command("Question, why is it wrong?")
        self.voice.command("Question.")
        self.assertEqual(self.voice.status(), "Heard: ask")
        self.now += control.SHOW_S
        self.assertEqual(self.voice.status(), "Ask your question")
        self.voice.command("Which hole is next?")
        self.voice.command("Which hole is next?")   # the window closed with the question
        self.assertEqual(self.asked, ["why is it wrong?", "Which hole is next?"])

    def test_a_command_or_a_long_wait_ends_the_question(self):
        self.begin()
        self.voice.command("question")
        self.voice.command("cancel")
        self.voice.command("Which hole is next?")
        self.voice.command("question")
        self.now += control.ASK_S
        self.voice.command("Which hole is next?")
        self.assertEqual(self.asked, [])

    def test_bystanders_words_are_counted_not_kept(self):
        self.begin()
        with mock.patch.object(control, "log_event") as log:
            self.voice.command("Did you hear about Dave?")
            self.assertEqual(self.voice.status(), "Listening")
            self.voice.command("Hand me that")
        self.assertEqual([c.kwargs for c in log.call_args_list],
                         [{"intent": "ignored", "text": "(5 words)"}, {"intent": "ignored", "text": "(3 words)"}])
        self.assertIn("Not a command", self.voice.status())
        self.assertIn("heard", events.KINDS)

    def test_stop_listening_and_the_key(self):
        self.begin()
        self.voice.command("stop listening")
        self.assertFalse(self.voice.listening)
        self.voice.toggle()
        self.assertTrue(self.voice.listening)

    def test_the_screen_says_what_to_say_only_while_listening(self):
        self.begin()
        self.assertEqual(self.screen.card(READY)[2], 'Say "check" when it is in.')
        self.voice.toggle()
        self.assertEqual(self.screen.card(READY)[2], "Press N when it is in.")
        for state in (ears.LOADING, ears.LISTENING, ears.HEARING, ears.OFF, ears.NO_MIC, ears.FAILED):
            self.voice.ears.state = state
            self.assertEqual(self.screen.draw(FRAME, READY).shape, (H, W, 3))

    def test_say_check(self):
        self.assertEqual(say_check("Not sure yet. Press n again."), 'Not sure yet. Say "check" again.')
        self.assertEqual(say_check("Swap it, press U."), 'Swap it, say "next unit".')
        self.assertEqual(say_check("Press C when you have done it."), "Press C when you have done it.")

    # ------------------------------------------------------------ in the frame loop

    def loop(self, script, learner=None, panel=None):
        """script: per frame, a key code or a str said just before that frame."""
        script = iter(script)

        def key():
            step = next(script)
            if isinstance(step, str):
                self.voice.ears.queue.append(step)
                return -1
            return step
        return mentor_view.run(FakeCap(), FakeGate(), self.mentor, show=lambda img: None, key=key,
                               status=lambda: "", voice=self.voice, learner=learner, panel=panel)

    def test_said_in_the_loop(self):
        self.begin(RIGHT)
        self.mentor.key = mock.Mock()
        self.assertEqual(self.loop(["check it", -1, ord("q")]), 0)
        self.mentor.key.assert_called_once_with("n")

    def test_nothing_said_reaches_the_leads_panel_or_acts_while_it_is_open(self):
        self.begin()
        self.mentor.key, panel = mock.Mock(), mock.Mock(active=True)
        words = [p for ps in commands.PHRASES.values() for p in ps] + ["yes", "why", "one two three four"]
        q = iter([*words, -1])

        def key():
            step = next(q, None)
            if step is None:
                panel.active = False
                return ord("q")
            self.voice.ears.queue.append(step) if isinstance(step, str) else None
            return -1
        mentor_view.run(FakeCap(), FakeGate(), self.mentor, show=lambda img: None, key=key, status=lambda: "",
                        voice=self.voice, panel=panel)
        self.mentor.key.assert_not_called()
        self.assertEqual((self.units, self.asked, {c.args for c in panel.key.call_args_list}), ([], [], {(-1,)}))
        panel.open.assert_not_called()

    def test_while_typing_speech_fills_the_box_and_only_enter_sends_it(self):
        self.begin()
        self.mentor.key = mock.Mock()
        self.loop([ord("?"), ord("w"), "check it", "next unit", -1, 13, ord("q")])
        self.assertEqual(self.asked, ["w check it next unit"])
        self.mentor.key.assert_not_called()

    def test_a_colour_answer_is_one_of_the_words_or_nothing(self):
        self.begin()
        self.assertEqual(self.voice.dictate("", "Red.", answering=True), "red")
        self.assertEqual(self.voice.dictate("red", "Blue.", answering=True), "blue")
        self.assertEqual(self.voice.dictate("red", "read it", answering=True), "red")


class ModelTests(unittest.TestCase):
    def fetch(self, names):
        def fetch(name, into):
            path = Path(into) / name
            if name == models.VAD:
                path.write_bytes(b"vad")
                return path
            with tarfile.open(path, "w:bz2") as tar:
                for n in names:
                    info = tarfile.TarInfo(n)
                    info.size = 1
                    tar.addfile(info, io.BytesIO(b"x"))
            return path
        return fetch

    def test_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "voices" / "m"
            self.assertEqual(len(models.missing(folder)), 3)
            models.install(folder, self.fetch(["a/model.int8.onnx", "a/tokens.txt", "../../evil.txt"]))
            self.assertEqual(models.missing(folder), [])
            self.assertEqual(sorted(p.name for p in Path(tmp).rglob("*") if p.is_file()), sorted(models.FILES))

    def test_an_incomplete_archive_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            models.install(Path(tmp) / "m", self.fetch(["a/tokens.txt"]))

    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(models.urllib.request, "urlopen", return_value=io.BytesIO(b"other")), \
                self.assertRaisesRegex(ValueError, "sha256"):
            models._fetch(models.VAD, tmp)


if __name__ == "__main__":
    unittest.main()
