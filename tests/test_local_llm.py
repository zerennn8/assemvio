"""assemvio/local_llm.py: the local language model through Ollama. Fake HTTP: no Ollama, no model."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

from assemvio import local_llm
from assemvio.board import Board
from assemvio.compile_text import PLAN_SCHEMA, compile_plan
from assemvio.plan import PlanError

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
NARRATION = "First the red wire goes into terminal 2. Then blue into terminal 3."
DEMO = json.loads((ROOT / "config" / "plan_demo.json").read_text())


class FakePost:
    def __init__(self, content=None, status=200, raises=None):
        self.calls, self.content, self.status, self.raises = [], content, status, raises

    def __call__(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "body": json, "timeout": timeout})
        if self.raises:
            raise self.raises
        body = {"model": local_llm.DEFAULT_MODEL, "message": {"role": "assistant", "content": self.content},
                "done": True, "eval_count": 120, "eval_duration": 20_000_000_000}
        return SimpleNamespace(status_code=self.status, text="model not found", json=lambda: body)


class ThinkTests(unittest.TestCase):
    """ASSEMVIO_LLM_THINK -> Ollama's top-level `think` (docs.ollama.com/capabilities/thinking)."""
    MSG = [{"role": "user", "content": "hi"}]

    def sent(self, env=None, **kw):
        post = FakePost("{}")
        with mock.patch.dict(os.environ, env or {}, clear=False):
            os.environ.pop("ASSEMVIO_LLM_THINK", None) if env is None else None
            local_llm.LocalModel(post=post, **kw)(self.MSG)
        return post.calls[0]["body"]

    def test_the_default_is_off(self):
        self.assertIs(self.sent()["think"], False)

    def test_the_env_var_sets_the_level(self):
        self.assertEqual(self.sent({"ASSEMVIO_LLM_THINK": "high"})["think"], "high")

    def test_true_and_false_are_booleans(self):
        self.assertIs(self.sent({"ASSEMVIO_LLM_THINK": "true"})["think"], True)
        self.assertIs(self.sent({"ASSEMVIO_LLM_THINK": "off"})["think"], False)

    def test_default_sends_no_think_field_so_the_model_decides(self):
        self.assertNotIn("think", self.sent({"ASSEMVIO_LLM_THINK": "default"}))

    def test_the_argument_beats_the_env_var(self):
        self.assertEqual(self.sent({"ASSEMVIO_LLM_THINK": "high"}, think="medium")["think"], "medium")

    def test_an_argument_equal_to_the_default_still_beats_the_env_var(self):
        self.assertEqual(self.sent({"ASSEMVIO_LLM_THINK": "high"}, think="off")["think"], False)

    def test_a_think_field_is_a_request_option_not_a_model_option(self):
        body = self.sent()
        self.assertNotIn("think", body["options"])


class AskTests(unittest.TestCase):
    def test_compile_plan_through_the_local_model_gives_the_demo_plan(self):
        post = FakePost(json.dumps(DEMO))
        self.assertEqual(compile_plan(NARRATION, BOARD, ask=local_llm.LocalModel(post=post)), DEMO)
        body = post.calls[0]["body"]
        self.assertEqual(post.calls[0]["url"], "http://localhost:11434/api/chat")
        self.assertEqual(body["model"], "qwen3.5:9b")
        self.assertEqual(body["format"], PLAN_SCHEMA)   # Ollama's structured output: the same schema as the model's
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])

    def test_the_board_check_still_refuses_an_unknown_slot(self):
        bad = {"steps": [{"id": 1, "instruction": "x", "verification": "visual",
                          "place": [{"slot": "T99", "part": "red wire"}]}]}
        with self.assertRaises(PlanError):
            compile_plan(NARRATION, BOARD, ask=local_llm.LocalModel(post=FakePost(json.dumps(bad))))

    def test_gpu_layers_go_to_num_gpu_when_set(self):
        post = FakePost(json.dumps(DEMO))
        local_llm.LocalModel(post=post, gpu_layers=30)([{"role": "user", "content": "hi"}])
        self.assertEqual(post.calls[0]["body"]["options"]["num_gpu"], 30)

    def test_warm_loads_the_model_with_no_messages_and_keeps_it_loaded(self):
        post = FakePost("")
        self.assertTrue(local_llm.warm(local_llm.LocalModel(post=post)))
        self.assertEqual(post.calls[0]["body"]["messages"], [])
        self.assertEqual(post.calls[0]["body"]["keep_alive"], "1h")

    def test_warm_never_raises(self):
        for post in (FakePost(raises=requests.ConnectionError("refused")), FakePost(status=404)):
            with self.assertLogs("assemvio.local_llm", "WARNING"):
                self.assertFalse(local_llm.warm(local_llm.LocalModel(post=post)))

    def test_tokens_per_second_is_reported(self):
        reply = local_llm.LocalModel(post=FakePost("{}"))([{"role": "user", "content": "hi"}])
        self.assertAlmostEqual(reply.tok_per_s, 6.0)

    def test_ollama_not_running_says_so(self):
        ask = local_llm.LocalModel(post=FakePost(raises=requests.ConnectionError("refused")))
        with self.assertRaisesRegex(local_llm.LocalModelError, "ollama serve"):
            ask([{"role": "user", "content": "hi"}])

    def test_a_model_that_is_not_pulled_says_how_to_get_it(self):
        with self.assertRaisesRegex(local_llm.LocalModelError, "ollama pull qwen3.5:9b"):
            local_llm.LocalModel(post=FakePost("x", status=404))([{"role": "user", "content": "hi"}])

    def test_http_error_raises(self):
        with self.assertRaisesRegex(local_llm.LocalModelError, "500"):
            local_llm.LocalModel(post=FakePost("x", status=500))([{"role": "user", "content": "hi"}])

    def test_an_image_goes_on_the_last_user_message_and_the_callers_messages_are_untouched(self):
        import base64
        post, messages = FakePost("ok"), [{"role": "system", "content": "s"}, {"role": "user", "content": "what is this?"}]
        local_llm.LocalModel(post=post)(messages, image=b"\xff\xd8 jpeg")
        sent = post.calls[0]["body"]["messages"]
        self.assertEqual(sent[1]["images"], [base64.b64encode(b"\xff\xd8 jpeg").decode()])
        self.assertNotIn("images", sent[0])
        self.assertNotIn("images", messages[1])

    def test_a_frame_is_sent_as_jpeg(self):
        import base64
        import numpy as np
        post = FakePost("ok")
        local_llm.LocalModel(post=post)([{"role": "user", "content": "hi"}], image=np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(base64.b64decode(post.calls[0]["body"]["messages"][0]["images"][0])[:2], b"\xff\xd8")


class SettingsTests(unittest.TestCase):
    def test_model_url_and_layers_come_from_the_environment(self):
        env = {"ASSEMVIO_LLM_MODEL": "other:4b", "ASSEMVIO_OLLAMA_URL": "http://box:1/", "ASSEMVIO_LLM_GPU_LAYERS": "20"}
        with mock.patch.dict(os.environ, env):
            m = local_llm.LocalModel()
        self.assertEqual((m.model, m.url, m.gpu_layers), ("other:4b", "http://box:1/api/chat", 20))

    def test_compile_plan_uses_the_local_model_when_no_ask_is_given(self):
        post = FakePost(json.dumps(DEMO))
        with mock.patch.object(local_llm.requests, "post", post):
            self.assertEqual(compile_plan(NARRATION, BOARD), DEMO)
        self.assertEqual(len(post.calls), 1)


if __name__ == "__main__":
    unittest.main()
