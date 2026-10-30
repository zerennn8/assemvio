"""Spend controls shared by every provider: the global kill switch and per-provider caps (assemvio/budget.py).

Every HTTP layer here is a fake that counts requests; nothing touches the network or the real ledgers.
"""
import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from assemvio import budget
from assemvio.budget import ApiDisabled, BudgetExceeded

FAKE_KEY = "sk-fake-0123456789"


class CountingPost:
    """Any provider's HTTP layer: counts calls and fails the test if one gets through."""
    def __init__(self):
        self.calls = 0

    def __call__(self, *a, **kw):
        self.calls += 1
        raise AssertionError("HTTP request made while the API is disabled")

    post = __call__     # requests.Session-shaped for the voice client


def import_perceive():
    """assemvio.perceive, with a stand-in meta_sam_parser when the real one isn't installed (only parsing uses it)."""
    if importlib.util.find_spec("meta_sam_parser") is None:
        stub = types.ModuleType("meta_sam_parser")
        for name in ("ResponsesStreamError", "decode_mask_to_raster", "image_segmentation_format",
                     "parse_responses_stream"):
            setattr(stub, name, Exception if name.endswith("Error") else (lambda *a, **k: None))
        sys.modules["meta_sam_parser"] = stub
    return importlib.import_module("assemvio.perceive")


class KillSwitchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.post = CountingPost()

    def test_default_global_cap_is_50(self):
        self.assertEqual(budget.global_cap({}), 50)

    def test_api_disabled_is_a_budget_exceeded(self):
        # so every caller that already handles a spent budget handles a disabled API the same way
        self.assertTrue(issubclass(ApiDisabled, BudgetExceeded))

    def test_sam_makes_no_request_when_disabled(self):
        with mock.patch.dict(sys.modules):
            perceive = import_perceive()
            env = {"META_API_KEY": FAKE_KEY, "MAX_API_CALLS": "10", "ASSEMVIO_API_MAX_CALLS": "0"}
            client = perceive.SamClient(post=self.post, env=env, cache_dir=self.dir)
            with self.assertRaises(ApiDisabled):
                client.segment(np.zeros((8, 8, 3), np.uint8), ["wire"])
        self.assertEqual(self.post.calls, 0)

    def test_spark_makes_no_request_when_disabled(self):
        from assemvio.spark import SparkClient
        env = {"META_API_KEY": FAKE_KEY, "ASSEMVIO_API_MAX_CALLS": "0"}
        client = SparkClient(post=self.post, env=env, cache_dir=self.dir)
        with self.assertRaises(ApiDisabled):
            client.ask([{"role": "user", "content": "hi"}])
        self.assertEqual(self.post.calls, 0)

    def test_glimmer_makes_no_request_when_disabled(self):
        from assemvio import glimmer
        with mock.patch.dict("os.environ", {"ASSEMVIO_API_MAX_CALLS": "0"}):
            with self.assertRaises(ApiDisabled):
                glimmer.make_ask(post=self.post)([{"role": "user", "content": "hi"}])
        self.assertEqual(self.post.calls, 0)

    def test_voice_makes_no_request_when_disabled(self):
        from assemvio.voice import audio
        from assemvio.voice.client import TranscribeClient
        from assemvio.voice.config import VoiceConfig
        config = VoiceConfig(api_key=FAKE_KEY, max_api_calls=10, cache_dir=self.dir / "cache",
                             ledger=self.dir / "calls.json")
        client = TranscribeClient(config, session=self.post, sleep=lambda s: None)
        wav = audio.encode_wav(np.zeros(1600, np.float32), 16_000)
        with mock.patch.dict("os.environ", {"ASSEMVIO_API_MAX_CALLS": "0"}):
            with self.assertRaises(ApiDisabled):
                client.transcribe_wav(wav)
        self.assertEqual(self.post.calls, 0)


class ProviderCapTests(unittest.TestCase):
    """effective cap = min(provider cap, global cap); an unset provider cap leaves only the global one."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_effective_cap_is_the_smaller_of_provider_and_global(self):
        for env, want in [({}, 50), ({"ASSEMVIO_SPARK_MAX": "7"}, 7),
                          ({"ASSEMVIO_SPARK_MAX": "70", "ASSEMVIO_API_MAX_CALLS": "20"}, 20),
                          ({"ASSEMVIO_SAM_MAX": "3"}, 50), ({"ASSEMVIO_SPARK_MAX": "oops"}, 0)]:
            with self.subTest(env=env):
                self.assertEqual(budget.effective_cap("spark", environ=env), want)

    def test_an_older_provider_limit_still_counts(self):
        # MAX_API_CALLS (SAM, voice) and Spark's built-in 50 stay as one more ceiling
        self.assertEqual(budget.effective_cap("sam", 5, {"ASSEMVIO_SAM_MAX": "9"}), 5)

    def test_unknown_provider_is_refused(self):
        with self.assertRaises(ValueError):
            budget.effective_cap("ollama", environ={})

    def test_sam_cap(self):
        with mock.patch.dict(sys.modules):
            perceive = import_perceive()
            env = {"MAX_API_CALLS": "10", "ASSEMVIO_SAM_MAX": "4"}
            self.assertEqual(perceive.SamClient(post=CountingPost(), env=env, cache_dir=self.dir).budget.max_calls, 4)

    def test_spark_cap(self):
        from assemvio.spark import SparkClient
        env = {"ASSEMVIO_SPARK_MAX": "9", "ASSEMVIO_API_MAX_CALLS": "6"}
        self.assertEqual(SparkClient(post=CountingPost(), env=env, cache_dir=self.dir).budget.max_calls, 6)

    def test_voice_cap(self):
        from assemvio.voice.client import TranscribeClient
        from assemvio.voice.config import VoiceConfig
        config = VoiceConfig(api_key=FAKE_KEY, max_api_calls=30, ledger=self.dir / "calls.json")
        with mock.patch.dict("os.environ", {"ASSEMVIO_VOICE_MAX": "2"}):
            client = TranscribeClient(config, session=CountingPost())
        self.assertEqual((client.budget.max_calls, client.calls_remaining), (2, 2))


if __name__ == "__main__":
    unittest.main()
