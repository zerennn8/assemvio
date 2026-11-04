"""The mentor's words reach the audio layer through the real speak() (assemvio.tts_piper.speak, the one
scripts/mentor_demo.py passes in): "Checking." on n, then the FAIL message for a wrong wire. Once on the
Piper path and once on the pyttsx3 fallback. Fake voice, fake engine: no model file, no audio device."""
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from assemvio import tts_piper
from assemvio.board import Board
from assemvio.crosscheck import Look
from assemvio.mentor import CHECKING_SAID, Mentor, View
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan
from assemvio.voice import mic_state, tts

logging.getLogger("assemvio.voice").addHandler(logging.NullHandler())

ROOT = Path(__file__).resolve().parent.parent
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", Board.load(ROOT / "config" / "board_paper.json"))
FAIL_SAID = "Terminal 2 needs the red wire."   # step 1 wants red in T2; both witnesses see blue there


def blue_in_t2(frame):
    seen = Observation({"T2": Seen("blue wire", 90.0)}, set())
    return Look(seen, seen)


def run_wrong_wire_check():
    """Step 1, n pressed, a few clear frames: the mentor says Checking., then the FAIL message."""
    m = Mentor(PLAN, perceive=blue_in_t2, speak=tts_piper.speak)
    m.start()
    m.key("n")
    for _ in range(5):
        m.frame("frame", View(True, "clear"))
    return m


class PiperVoice:
    def __init__(self):
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        yield SimpleNamespace(audio_int16_bytes=b"\x00\x00", sample_rate=22050)


class Engine:
    """Stands in for a pyttsx3 engine."""

    def __init__(self, said):
        self.said = said

    def say(self, text):
        self.said.append((text, mic_state.mic_muted()))

    def runAndWait(self):
        pass

    def stop(self):
        pass


class MentorSpeaksThroughSpeakTests(unittest.TestCase):
    def test_piper_path_says_checking_then_the_fail_message_with_the_mic_muted(self):
        voice, muted = PiperVoice(), []

        def play(chunks, on_first):
            for _ in chunks:
                on_first()
                muted.append(mic_state.mic_muted())

        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "voice.onnx"
            model.write_bytes(b"onnx")
            speaker = tts_piper.make_speak(model, load=lambda p: voice, play=play)
            with mock.patch.object(tts_piper, "_default", speaker):
                m = run_wrong_wire_check()
        self.assertEqual(m.last.state, "FAIL")
        self.assertIn(CHECKING_SAID, voice.texts)
        self.assertIn(FAIL_SAID, voice.texts)
        self.assertLess(voice.texts.index(CHECKING_SAID), voice.texts.index(FAIL_SAID))
        self.assertTrue(muted and all(muted))
        self.assertFalse(mic_state._speaking.is_set())

    def test_fallback_path_says_checking_then_the_fail_message(self):
        said = []
        speaker = tts_piper.make_speak(Path("/nowhere/voice.onnx"))   # no model: the pyttsx3 voice
        with mock.patch.object(tts_piper, "_default", speaker), \
                mock.patch.object(tts, "_new_engine", lambda: Engine(said)):
            m = run_wrong_wire_check()
        texts = [t for t, _ in said]
        self.assertEqual(m.last.state, "FAIL")
        self.assertLess(texts.index(CHECKING_SAID), texts.index(FAIL_SAID))
        self.assertTrue(all(was_muted for _, was_muted in said))
        self.assertFalse(mic_state._speaking.is_set())


if __name__ == "__main__":
    unittest.main()
