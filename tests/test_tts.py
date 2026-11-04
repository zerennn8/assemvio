"""assemvio.voice.tts.speak (pyttsx3, the fallback under Piper): blocks, mutes the mic, never raises.
Moved unchanged from tests/test_voice.py when voice input left the submission (Nov 4). No audio device."""
import logging
import unittest
from unittest import mock

from assemvio.voice import mic_state, tts

logging.getLogger("assemvio.voice").addHandler(logging.NullHandler())


class FakeEngine:
    def __init__(self, fail=False):
        self.said = []
        self.fail = fail
        self.muted_during_speech = []

    def say(self, text):
        if self.fail:
            raise RuntimeError("no audio device")
        self.said.append(text)

    def runAndWait(self):
        self.muted_during_speech.append(mic_state.mic_muted())

    def setProperty(self, *a):
        pass

    def stop(self):
        self.stopped = True


class SpeakTests(unittest.TestCase):
    def patch(self, obj, attr, value):
        patcher = mock.patch.object(obj, attr, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_each_speak_gets_a_fresh_engine(self):
        # pyttsx3 2.99's SAPI5 driver goes silent after its first runAndWait(): a reused engine
        # returns in ~0.3 s and says nothing (seen live, Oct 28). So every speak() builds its own.
        engines = []

        def new_engine():
            engines.append(FakeEngine())
            return engines[-1]

        self.patch(tts, "_new_engine", new_engine)
        tts.speak("Next, slot three.")
        tts.speak("What's next?")
        self.assertEqual([e.said for e in engines], [["Next, slot three."], ["What's next?"]])
        self.assertTrue(all(getattr(e, "stopped", False) for e in engines))

    def test_speak_blocks_and_mutes_mic(self):
        engine = FakeEngine()
        self.patch(tts, "_new_engine", lambda: engine)
        tts.speak("Next, slot three.")
        self.assertEqual(engine.said, ["Next, slot three."])
        self.assertEqual(engine.muted_during_speech, [True])
        self.assertTrue(mic_state.mic_muted())  # tail guard still active right after
        mic_state._last_speech_end = 0.0
        self.assertFalse(mic_state.mic_muted())

    def test_speak_ignores_empty_text(self):
        engine = FakeEngine()
        self.patch(tts, "_new_engine", lambda: engine)
        tts.speak("   ")
        tts.speak(None)
        self.assertEqual(engine.said, [])

    def test_speak_never_raises_and_unmutes(self):
        engine = FakeEngine(fail=True)
        self.patch(tts, "_new_engine", lambda: engine)
        with self.assertLogs("assemvio.voice", level="ERROR"):
            tts.speak("hello")
        self.assertFalse(mic_state._speaking.is_set())
        self.assertTrue(engine.stopped)  # released even when it failed


if __name__ == "__main__":
    unittest.main()
