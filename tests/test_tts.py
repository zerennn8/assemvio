"""assemvio.voice.tts.speak (pyttsx3, the fallback under Piper) and voice/mic_state. Fake engine, no audio
device. Rebuilt Nov 4 from the public interface."""
import logging
import threading
import unittest
from unittest import mock

from assemvio.voice import mic_state, tts

logging.getLogger("assemvio.voice").addHandler(logging.NullHandler())


class Engine:
    """A pyttsx3 engine stand-in: records what it was told and whether the mic was muted at the time."""

    def __init__(self, broken=False):
        self.broken, self.lines, self.muted, self.stops = broken, [], [], 0

    def say(self, text):
        self.muted.append(mic_state.mic_muted())
        if self.broken:
            raise OSError("no output device")
        self.lines.append(text)

    def runAndWait(self):
        pass

    def stop(self):
        self.stops += 1


class SpeakTests(unittest.TestCase):
    def use(self, factory):
        p = mock.patch.object(tts, "_new_engine", factory)
        p.start()
        self.addCleanup(p.stop)

    def test_one_fresh_engine_per_line(self):
        # A reused SAPI5 engine goes silent after its first runAndWait() (seen live, Oct 28).
        made = []
        self.use(lambda: made.append(Engine()) or made[-1])
        tts.speak("Red wire into terminal 2.")
        tts.speak("Step 1 done.")
        self.assertEqual([e.lines for e in made], [["Red wire into terminal 2."], ["Step 1 done."]])
        self.assertEqual([e.stops for e in made], [1, 1])

    def test_mic_is_muted_while_speaking_and_for_the_tail(self):
        e = Engine()
        self.use(lambda: e)
        tts.speak("Checking.")
        self.assertEqual(e.muted, [True])
        self.assertFalse(mic_state._speaking.is_set())
        self.assertTrue(mic_state.mic_muted())   # inside TAIL_S
        with mock.patch.object(mic_state, "_last_speech_end", 0.0):
            self.assertFalse(mic_state.mic_muted())

    def test_blank_or_none_says_nothing_and_builds_no_engine(self):
        made = []
        self.use(lambda: made.append(Engine()) or made[-1])
        tts.speak("")
        tts.speak("   ")
        tts.speak(None)
        self.assertEqual(made, [])

    def test_a_broken_device_is_logged_never_raised_and_releases_everything(self):
        e = Engine(broken=True)
        self.use(lambda: e)
        with self.assertLogs("assemvio.voice", level="ERROR"):
            tts.speak("Terminal 2 needs the red wire.")
        self.assertEqual(e.stops, 1)
        self.assertFalse(mic_state._speaking.is_set())

    def test_engine_init_failure_is_logged_never_raised(self):
        def no_engine():
            raise RuntimeError("SAPI5 unavailable")
        self.use(no_engine)
        with self.assertLogs("assemvio.voice", level="ERROR"):
            tts.speak("Step 1 done.")
        self.assertFalse(mic_state._speaking.is_set())


class MicStateTests(unittest.TestCase):
    def test_nested_speaking_stays_muted_until_the_outer_stop(self):
        mic_state.start_speaking()
        mic_state.start_speaking()   # Piper falling back to pyttsx3 inside its own line
        mic_state.stop_speaking()
        self.assertTrue(mic_state._speaking.is_set())
        mic_state.stop_speaking()
        self.assertFalse(mic_state._speaking.is_set())

    def test_an_extra_stop_never_goes_negative(self):
        mic_state.stop_speaking()
        mic_state.start_speaking()
        self.assertTrue(mic_state._speaking.is_set())
        mic_state.stop_speaking()
        self.assertFalse(mic_state._speaking.is_set())

    def test_two_threads_speaking_do_not_corrupt_the_flag(self):
        def talk():
            for _ in range(200):
                mic_state.start_speaking()
                mic_state.stop_speaking()
        ts = [threading.Thread(target=talk) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertFalse(mic_state._speaking.is_set())


if __name__ == "__main__":
    unittest.main()
