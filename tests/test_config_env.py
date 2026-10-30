"""assemvio/config_env.py: ASSEMVIO_* first, the old pre-rename name as a deprecated fallback."""
import unittest

from assemvio import config_env

OLD = config_env.OLD_PREFIX + "COMPILER"


class TestGetEnv(unittest.TestCase):
    def test_new_name_wins_and_warns_nothing(self):
        env = {"ASSEMVIO_COMPILER": "glimmer", OLD: "spark"}
        with self.assertNoLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_COMPILER", "x", environ=env), "glimmer")

    def test_old_name_is_read_with_one_deprecation_line(self):
        with self.assertLogs("assemvio.config_env", "WARNING") as logs:
            self.assertEqual(config_env.get("ASSEMVIO_COMPILER", "x", environ={OLD: "glimmer"}), "glimmer")
        self.assertEqual(len(logs.output), 1)
        self.assertIn(OLD, logs.output[0])
        self.assertIn("ASSEMVIO_COMPILER", logs.output[0])
        self.assertNotIn("\n", logs.output[0])

    def test_neither_gives_the_default(self):
        with self.assertNoLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_COMPILER", "spark", environ={}), "spark")
            self.assertIsNone(config_env.get("ASSEMVIO_COMPILER", environ={}))

    def test_only_assemvio_names(self):
        with self.assertRaises(ValueError):
            config_env.get("MAX_API_CALLS", environ={})

    def test_reads_os_environ_by_default(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {config_env.OLD_PREFIX + "PIPER_MODEL": "/old.onnx"}, clear=True), \
                self.assertLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_PIPER_MODEL"), "/old.onnx")


class TestCallSites(unittest.TestCase):
    def test_old_compiler_name_still_picks_glimmer(self):
        from unittest import mock
        from assemvio import glimmer
        with mock.patch.dict("os.environ", {OLD: "glimmer"}, clear=True), self.assertLogs("assemvio.config_env"):
            self.assertIsInstance(glimmer.compiler_ask(), glimmer.OllamaAsk)

    def test_old_piper_name_still_picks_the_model(self):
        from pathlib import Path
        from unittest import mock
        from assemvio import tts_piper
        with mock.patch.dict("os.environ", {config_env.OLD_PREFIX + "PIPER_MODEL": "/x/y.onnx"}, clear=True), \
                self.assertLogs("assemvio.config_env"):
            self.assertEqual(tts_piper.model_path(), Path("/x/y.onnx"))


if __name__ == "__main__":
    unittest.main()
