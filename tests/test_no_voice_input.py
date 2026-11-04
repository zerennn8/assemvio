"""Voice input is out of the submission (Nov 4 authorship audit): keys are the only control path.
Spoken output (Piper / pyttsx3 speak) stays."""
import contextlib
import importlib
import inspect
import io
import unittest


class NoVoiceInputTests(unittest.TestCase):
    def test_demo_has_no_voice_flags(self):
        from scripts import mentor_demo
        for flag in ("--voice", "--voice-loose"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    mentor_demo.parser().parse_args([flag])

    def test_listener_and_transcribe_modules_are_gone(self):
        for name in ("listener", "intents", "bridge", "client", "api", "record", "audio", "schema", "config"):
            with self.subTest(module=name), self.assertRaises(ModuleNotFoundError):
                importlib.import_module(f"assemvio.voice.{name}")

    def test_frame_loop_takes_keys_only(self):
        from assemvio.vision import mentor_view
        params = inspect.signature(mentor_view.run).parameters
        self.assertNotIn("voice", params)
        self.assertNotIn("scrub_ignored", params)
        self.assertFalse(hasattr(mentor_view, "heard_keys"))

    def test_spoken_output_stays(self):
        from assemvio import tts_piper
        from assemvio.voice import cue, mic_state, tts
        self.assertTrue(callable(tts_piper.speak) and callable(tts.speak) and callable(cue.tick))
        self.assertTrue(callable(mic_state.mic_muted))


if __name__ == "__main__":
    unittest.main()
