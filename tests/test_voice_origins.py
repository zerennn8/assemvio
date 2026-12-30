"""The Nov 4 authorship audit removed the first voice input. Today's (commands, ears, control, models) was written from
scratch on Dec 30, 2026 without reading it; the removed modules must not come back."""
import importlib
import unittest


class VoiceOriginTests(unittest.TestCase):
    def test_listener_and_transcribe_modules_are_gone(self):
        for name in ("listener", "intents", "bridge", "client", "api", "record", "audio", "schema", "config"):
            with self.subTest(module=name), self.assertRaises(ModuleNotFoundError):
                importlib.import_module(f"assemvio.voice.{name}")

    def test_spoken_output_stays(self):
        from assemvio import tts_piper
        from assemvio.voice import cue, mic_state, tts
        self.assertTrue(callable(tts_piper.speak) and callable(tts.speak) and callable(cue.tick))
        self.assertTrue(callable(mic_state.mic_muted))


if __name__ == "__main__":
    unittest.main()
