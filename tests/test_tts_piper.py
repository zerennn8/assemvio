"""assemvio/tts_piper.py: Piper behind speak(text), with the old voice as fallback. Fake voice and player: no
model file, no audio device."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from assemvio import tts_piper
from assemvio.voice import mic_state


class FakeVoice:
    def __init__(self, fail=False):
        self.texts, self.fail = [], fail

    def synthesize(self, text):
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("onnx blew up")
        for i, sentence in enumerate(s for s in text.split(".") if s.strip()):
            yield SimpleNamespace(audio_int16_bytes=bytes([i]) * 4, sample_rate=22050)


class Recorder:
    def __init__(self):
        self.played, self.fallback, self.muted = [], [], []

    def play(self, chunks, on_first):
        for c in chunks:
            if not self.played:
                on_first()
            self.muted.append(mic_state._speaking.is_set())
            self.played.append((c.audio_int16_bytes, c.sample_rate))


def model_file(d):
    p = Path(d) / "voice.onnx"
    p.write_bytes(b"onnx")
    return p


class PiperSpeakTests(unittest.TestCase):
    def setUp(self):
        self.rec, self.loads = Recorder(), []

    def speaker(self, path, voice=None):
        def load(p):
            self.loads.append(p)
            return voice or FakeVoice()
        return tts_piper.make_speak(path, load=load, play=self.rec.play, fallback=self.rec.fallback.append)

    def test_no_model_file_falls_back_to_the_current_voice(self):
        speak = self.speaker(Path("/nowhere/voice.onnx"))
        speak("Red wire into terminal 2.")
        self.assertEqual(self.rec.fallback, ["Red wire into terminal 2."])
        self.assertEqual(self.loads, [])

    def test_every_sentence_is_played_in_order_with_the_mic_muted(self):
        with tempfile.TemporaryDirectory() as d:
            speak = self.speaker(model_file(d))
            speak("Step 2 done. Blue wire next.")
        self.assertEqual([a for a, _ in self.rec.played], [b"\x00" * 4, b"\x01" * 4])
        self.assertEqual(self.rec.muted, [True, True])
        self.assertFalse(mic_state._speaking.is_set())
        self.assertEqual(self.rec.fallback, [])

    def test_the_voice_loads_once(self):
        with tempfile.TemporaryDirectory() as d:
            speak = self.speaker(model_file(d))
            speak("One.")
            speak("Two.")
        self.assertEqual(len(self.loads), 1)

    def test_first_audio_time_is_measured(self):
        with tempfile.TemporaryDirectory() as d:
            speak = self.speaker(model_file(d))
            speak("Step 2 done.")
        self.assertIsNotNone(speak.first_audio_s)
        self.assertLessEqual(speak.first_audio_s, speak.total_s)

    def test_a_synthesis_error_says_it_with_the_fallback_and_never_raises(self):
        with tempfile.TemporaryDirectory() as d:
            speak = self.speaker(model_file(d), FakeVoice(fail=True))
            speak("Red wire into terminal 2.")
        self.assertEqual(self.rec.fallback, ["Red wire into terminal 2."])
        self.assertFalse(mic_state._speaking.is_set())

    def test_a_load_error_falls_back_for_good(self):
        def bad(p):
            self.loads.append(p)
            raise ImportError("no piper")
        with tempfile.TemporaryDirectory() as d:
            speak = tts_piper.make_speak(model_file(d), load=bad, play=self.rec.play, fallback=self.rec.fallback.append)
            speak("One.")
            speak("Two.")
        self.assertEqual(self.rec.fallback, ["One.", "Two."])
        self.assertEqual(len(self.loads), 1)

    def test_empty_text_says_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            speak = self.speaker(model_file(d))
            speak("   ")
            speak(None)
        self.assertEqual(self.rec.played + self.rec.fallback, [])

    def test_model_path_comes_from_the_env_var(self):
        os.environ[tts_piper.MODEL_ENV] = "/x/y.onnx"
        try:
            self.assertEqual(tts_piper.model_path(), Path("/x/y.onnx"))
        finally:
            del os.environ[tts_piper.MODEL_ENV]
        self.assertEqual(tts_piper.model_path(), tts_piper.DEFAULT_MODEL)

    def test_the_default_voice_is_ljspeech_medium_under_voices(self):
        # Public domain (LJ Speech), trained from scratch: the voice the demo ships with.
        self.assertEqual(tts_piper.DEFAULT_MODEL.name, "en_US-ljspeech-medium.onnx")
        self.assertEqual(tts_piper.DEFAULT_MODEL.parent, tts_piper.ROOT / "voices")


if __name__ == "__main__":
    unittest.main()
