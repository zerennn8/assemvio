"""scripts/compile_once.py with a fake Ollama response only: no Ollama, no model, no model, no camera."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

from assemvio import local_llm
from scripts import compile_once

GOOD = {"steps": [
    {"id": 1, "instruction": "Red wire into terminal 2.", "why": "It is power.",
     "place": [{"slot": "T2", "part": "red wire"}], "verification": "visual"},
    {"id": 2, "instruction": "Blue wire into terminal 3.", "why": "It is ground.",
     "place": [{"slot": "T3", "part": "blue wire"}], "verification": "visual"}]}


class FakePost:
    def __init__(self, content, status=200):
        self.calls, self.content, self.status = [], content, status

    def __call__(self, url, json=None, timeout=None):
        self.calls.append(json)
        body = {"message": {"role": "assistant", "content": self.content}, "done": True,
                "eval_count": 100, "eval_duration": 20_000_000_000}   # 5 tok/s
        return SimpleNamespace(status_code=self.status, text="boom", json=lambda: body)


class CompileOnceTests(unittest.TestCase):
    def run_main(self, post):
        out = io.StringIO()
        # the real requests.post must never be reached
        with mock.patch("requests.post", side_effect=AssertionError("real HTTP call")), \
                redirect_stdout(out):
            code = compile_once.main([], post=post)
        return code, out.getvalue()

    def test_a_valid_reply_prints_the_plan_model_time_and_speed_and_exits_0(self):
        post = FakePost(json.dumps(GOOD))
        code, text = self.run_main(post)
        self.assertEqual(code, 0, text)
        self.assertIn(local_llm.DEFAULT_MODEL, text)
        self.assertIn("5.0 tok/s", text)
        self.assertIn("wall", text)
        self.assertIn("Red wire into terminal 2.", text)
        self.assertIn("Blue wire into terminal 3.", text)
        self.assertEqual(len(post.calls), 1)   # one local call
        user = post.calls[0]["messages"][1]["content"]
        self.assertIn("red into terminal 2 first, it's power. then blue into terminal 3, ground.", user)

    def test_a_valid_plan_for_the_wrong_job_exits_1(self):
        # Valid is not enough: a step left out is put back from the camera, which hid a bad compile (Dec 22).
        for steps in (GOOD["steps"][:1], GOOD["steps"][::-1],
                      GOOD["steps"] + [{"id": 3, "instruction": "Tighten.", "place": [], "verification": "human"}]):
            steps = [{**s, "id": i} for i, s in enumerate(steps, 1)]
            code, text = self.run_main(FakePost(json.dumps({"steps": steps})))
            self.assertEqual(code, 1, text)
            self.assertIn("FAIL", text)

    def test_a_plan_that_fails_validation_exits_1(self):
        bad = {"steps": [{"id": 1, "instruction": "x", "verification": "visual",
                          "place": [{"slot": "T99", "part": "red wire"}]}]}
        code, text = self.run_main(FakePost(json.dumps(bad)))
        self.assertEqual(code, 1)
        self.assertIn("FAIL", text)

    def test_a_reply_that_is_not_json_exits_1(self):
        code, text = self.run_main(FakePost("sorry, I can't"))
        self.assertEqual(code, 1)
        self.assertIn("FAIL", text)

    def test_ollama_down_says_so_and_exits_2(self):
        import requests

        def refuse(url, json=None, timeout=None):
            raise requests.ConnectionError("refused")
        code, text = self.run_main(refuse)
        self.assertEqual(code, 2)
        self.assertIn("ollama serve", text)


if __name__ == "__main__":
    unittest.main()
