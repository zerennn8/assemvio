"""knowforge/glimmer.py: Muse Glimmer through a local Ollama, for compile_plan. Fake HTTP: no Ollama, no model."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

from knowforge import glimmer
from knowforge.board import Board
from knowforge.compile_text import PLAN_SCHEMA, compile_plan
from knowforge.plan import PlanError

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
        body = {"model": glimmer.DEFAULT_MODEL, "message": {"role": "assistant", "content": self.content},
                "done": True, "eval_count": 120, "eval_duration": 20_000_000_000}
        return SimpleNamespace(status_code=self.status, text="model not found", json=lambda: body)


class GlimmerAskTests(unittest.TestCase):
    def test_compile_plan_through_glimmer_gives_the_demo_plan(self):
        post = FakePost(json.dumps(DEMO))
        self.assertEqual(compile_plan(NARRATION, BOARD, ask=glimmer.make_ask(post=post)), DEMO)
        body = post.calls[0]["body"]
        self.assertEqual(post.calls[0]["url"], "http://localhost:11434/api/chat")
        self.assertEqual(body["model"], "muse-glimmer:30b-q4_K_M")
        self.assertEqual(body["format"], PLAN_SCHEMA)   # Ollama's structured output: the same schema as Spark's
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])

    def test_the_board_check_still_refuses_an_unknown_slot(self):
        bad = {"steps": [{"id": 1, "instruction": "x", "verification": "visual",
                          "place": [{"slot": "T99", "part": "red wire"}]}]}
        with self.assertRaises(PlanError):
            compile_plan(NARRATION, BOARD, ask=glimmer.make_ask(post=FakePost(json.dumps(bad))))

    def test_gpu_layers_go_to_num_gpu_when_set(self):
        post = FakePost(json.dumps(DEMO))
        glimmer.make_ask(post=post, gpu_layers=30)([{"role": "user", "content": "hi"}])
        self.assertEqual(post.calls[0]["body"]["options"]["num_gpu"], 30)

    def test_tokens_per_second_is_reported(self):
        reply = glimmer.make_ask(post=FakePost("{}"))([{"role": "user", "content": "hi"}])
        self.assertAlmostEqual(reply.tok_per_s, 6.0)

    def test_ollama_not_running_says_so(self):
        ask = glimmer.make_ask(post=FakePost(raises=requests.ConnectionError("refused")))
        with self.assertRaisesRegex(glimmer.GlimmerError, "ollama serve"):
            ask([{"role": "user", "content": "hi"}])

    def test_http_error_raises(self):
        with self.assertRaisesRegex(glimmer.GlimmerError, "404"):
            glimmer.make_ask(post=FakePost("x", status=404))([{"role": "user", "content": "hi"}])

    def test_an_image_is_refused_not_dropped(self):
        with self.assertRaises(glimmer.GlimmerError):
            glimmer.make_ask(post=FakePost("{}"))([{"role": "user", "content": "hi"}], image=b"jpg")


class ChooseTests(unittest.TestCase):
    def env(self, value):
        env = {k: v for k, v in os.environ.items() if k != glimmer.COMPILER_ENV}
        if value is not None:
            env[glimmer.COMPILER_ENV] = value
        return mock.patch.dict(os.environ, env, clear=True)

    def test_default_is_spark(self):
        from knowforge import spark
        with self.env(None):
            self.assertIs(glimmer.compiler_ask(), spark.ask)

    def test_glimmer_is_chosen_by_env(self):
        with self.env("Glimmer"):
            self.assertIsInstance(glimmer.compiler_ask(), glimmer.OllamaAsk)

    def test_an_unknown_value_is_refused(self):
        with self.env("llama"), self.assertRaisesRegex(ValueError, "glimmer|spark"):
            glimmer.compiler_ask()

    def test_compile_plan_uses_the_env_choice_when_no_ask_is_given(self):
        post = FakePost(json.dumps(DEMO))
        with self.env("glimmer"), mock.patch.object(glimmer.requests, "post", post):
            self.assertEqual(compile_plan(NARRATION, BOARD), DEMO)
        self.assertEqual(len(post.calls), 1)


if __name__ == "__main__":
    unittest.main()
