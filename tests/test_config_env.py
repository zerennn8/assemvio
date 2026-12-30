"""assemvio/config_env.py: ASSEMVIO_* first, the old pre-rename name as a deprecated fallback."""
import unittest

from assemvio import config_env

OLD = config_env.OLD_PREFIX + "LLM_MODEL"


class TestGetEnv(unittest.TestCase):
    def test_new_name_wins_and_warns_nothing(self):
        env = {"ASSEMVIO_LLM_MODEL": "new:1", OLD: "old:1"}
        with self.assertNoLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_LLM_MODEL", "x", environ=env), "new:1")

    def test_old_name_is_read_with_one_deprecation_line(self):
        with self.assertLogs("assemvio.config_env", "WARNING") as logs:
            self.assertEqual(config_env.get("ASSEMVIO_LLM_MODEL", "x", environ={OLD: "new:1"}), "new:1")
        self.assertEqual(len(logs.output), 1)
        self.assertIn(OLD, logs.output[0])
        self.assertIn("ASSEMVIO_LLM_MODEL", logs.output[0])
        self.assertNotIn("\n", logs.output[0])

    def test_neither_gives_the_default(self):
        with self.assertNoLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_LLM_MODEL", "answer", environ={}), "answer")
            self.assertIsNone(config_env.get("ASSEMVIO_LLM_MODEL", environ={}))

    def test_only_assemvio_names(self):
        with self.assertRaises(ValueError):
            config_env.get("MAX_API_CALLS", environ={})

    def test_reads_os_environ_by_default(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {config_env.OLD_PREFIX + "PIPER_MODEL": "/old.onnx"}, clear=True), \
                self.assertLogs("assemvio.config_env"):
            self.assertEqual(config_env.get("ASSEMVIO_PIPER_MODEL"), "/old.onnx")


class TestCallSites(unittest.TestCase):
    def test_old_ollama_name_still_sets_the_address(self):
        from unittest import mock
        from assemvio import local_llm
        with mock.patch.dict("os.environ", {config_env.OLD_PREFIX + "OLLAMA_URL": "http://box:1"}, clear=True), \
                self.assertLogs("assemvio.config_env"):
            self.assertEqual(local_llm.LocalModel().url, "http://box:1/api/chat")

    def test_old_piper_name_still_picks_the_model(self):
        from pathlib import Path
        from unittest import mock
        from assemvio import tts_piper
        with mock.patch.dict("os.environ", {config_env.OLD_PREFIX + "PIPER_MODEL": "/x/y.onnx"}, clear=True), \
                self.assertLogs("assemvio.config_env"):
            self.assertEqual(tts_piper.model_path(), Path("/x/y.onnx"))


class TestLoad(unittest.TestCase):
    """The .env is read into os.environ once, never over a variable that is already set."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = Path(tmp.name) / ".env"
        self.addCleanup(lambda: config_env._loaded.discard(self.env.resolve()))

    def test_load_fills_os_environ_from_the_file(self):
        import os
        from unittest import mock
        self.env.write_text("ASSEMVIO_VOICE_MAX=7\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            config_env.load(self.env)
            self.assertEqual(config_env.get("ASSEMVIO_VOICE_MAX"), "7")

    def test_load_never_overwrites_a_set_variable(self):
        import os
        from unittest import mock
        self.env.write_text("ASSEMVIO_VOICE_MAX=7\n")
        with mock.patch.dict(os.environ, {"ASSEMVIO_VOICE_MAX": "0"}, clear=True):
            config_env.load(self.env)
            self.assertEqual(config_env.get("ASSEMVIO_VOICE_MAX"), "0")

    def test_load_reads_the_file_once(self):
        import os
        from unittest import mock
        self.env.write_text("ASSEMVIO_VOICE_MAX=7\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            config_env.load(self.env)
            os.environ.pop("ASSEMVIO_VOICE_MAX")
            config_env.load(self.env)                     # a second call does not read the file again
            self.assertIsNone(config_env.get("ASSEMVIO_VOICE_MAX"))


if __name__ == "__main__":
    unittest.main()
