"""knowforge/spark.py: Muse Spark 1.3 (Standard) over Chat Completions, offline with a fake post()."""
import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from knowforge.budget import BudgetExceeded
from knowforge.spark import MAX_CALLS, MODEL, URL, SparkClient, SparkError

FAKE_KEY = "sk-test-not-a-real-key-456"


class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text, self.headers = status, body, text or json.dumps(body), {}

    def json(self):
        return self._body


def reply(content="T2 holds the red wire.", prompt=812, completion=95, reasoning=40, cached=0, finish="stop"):
    return FakeResponse(200, {
        "id": "chatcmpl-1", "object": "chat.completion", "model": MODEL,
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                  "completion_tokens_details": {"reasoning_tokens": reasoning},
                  "prompt_tokens_details": {"cached_tokens": cached}}})


class FakePost:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if not self.responses:
            raise AssertionError("unexpected extra request")
        return self.responses.pop(0)


class SparkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def client(self, *responses, max_calls=MAX_CALLS, key=FAKE_KEY):
        self.post = FakePost(*responses)
        env = {"META_API_KEY": key} if key else {}
        return SparkClient(post=self.post, env=env, cache_dir=self.dir, max_calls=max_calls,
                           today=lambda: "2026-10-29")

    def test_request_follows_the_docs(self):
        c = self.client(reply())
        r = c.ask([{"role": "user", "content": "What is in terminal 2?"}])
        req = self.post.calls[0]
        self.assertEqual(req["url"], "https://api.meta.ai/v1/chat/completions")
        self.assertEqual(req["headers"]["Authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(req["json"]["model"], "muse-spark-1.3")         # Standard, not -contributor
        self.assertEqual(req["json"]["messages"], [{"role": "user", "content": "What is in terminal 2?"}])
        self.assertIn("max_completion_tokens", req["json"])
        self.assertNotIn("max_tokens", req["json"])                      # deprecated in the schema
        self.assertEqual(r.text, "T2 holds the red wire.")
        self.assertFalse(r.cached)

    def test_image_goes_in_as_a_base64_jpeg_part_of_the_last_user_message(self):
        c = self.client(reply())
        img = np.zeros((20, 30, 3), np.uint8)
        c.ask([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is this?"}], image=img)
        msgs = self.post.calls[0]["json"]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": "Be brief."})
        text, image = msgs[1]["content"]
        self.assertEqual(text, {"type": "text", "text": "What is this?"})
        self.assertEqual(image["type"], "image_url")
        url = image["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        self.assertEqual(base64.b64decode(url.split(",", 1)[1])[:2], b"\xff\xd8")   # JPEG magic

    def test_json_schema_is_requested_and_parsed(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        c = self.client(reply(content='{"answer": "red wire in T2"}'))
        r = c.ask([{"role": "user", "content": "q"}], json_schema={"name": "Answer", "schema": schema})
        fmt = self.post.calls[0]["json"]["response_format"]
        self.assertEqual(fmt, {"type": "json_schema", "json_schema": {"name": "Answer", "schema": schema}})
        self.assertEqual(r.data, {"answer": "red wire in T2"})

    def test_bad_json_is_an_error(self):
        c = self.client(reply(content="not json"))
        with self.assertRaises(SparkError):
            c.ask([{"role": "user", "content": "q"}], json_schema={"name": "A", "schema": {"type": "object"}})

    def test_usage_latency_and_cost(self):
        c = self.client(reply(prompt=1_000_000, completion=1_000_000, cached=0))
        r = c.ask([{"role": "user", "content": "q"}])
        self.assertEqual((r.usage["prompt_tokens"], r.usage["completion_tokens"]), (1_000_000, 1_000_000))
        self.assertAlmostEqual(r.cost_usd, 1.25 + 4.25)                  # $/1M in, $/1M out (pricing page)
        self.assertGreaterEqual(r.latency_s, 0.0)

    def test_cached_input_tokens_are_cheaper(self):
        c = self.client(reply(prompt=1_000_000, completion=0, cached=1_000_000))
        self.assertAlmostEqual(c.ask([{"role": "user", "content": "q"}]).cost_usd, 0.15)

    def test_same_request_twice_is_one_call(self):
        c = self.client(reply())
        a = c.ask([{"role": "user", "content": "q"}])
        b = c.ask([{"role": "user", "content": "q"}])
        self.assertEqual(len(self.post.calls), 1)
        self.assertEqual(a.text, b.text)
        self.assertTrue(b.cached)
        self.assertEqual(b.cost_usd, 0.0)

    def test_cache_survives_a_new_client(self):
        self.client(reply()).ask([{"role": "user", "content": "q"}])
        fresh = self.client()                                            # no responses queued
        self.assertTrue(fresh.ask([{"role": "user", "content": "q"}]).cached)

    def test_own_ledger_caps_calls(self):
        c = self.client(reply("a"), reply("b"), max_calls=2)
        c.ask([{"role": "user", "content": "1"}])
        c.ask([{"role": "user", "content": "2"}])
        with self.assertRaises(BudgetExceeded):
            c.ask([{"role": "user", "content": "3"}])
        self.assertEqual(len(self.post.calls), 2)
        self.assertEqual(json.loads((self.dir / "calls.json").read_text()), {"2026-10-29": 2})

    def test_default_cap_is_50(self):
        # Builder, Oct 29: 50 a day for rehearsals (was 30).
        self.assertEqual(SparkClient(post=FakePost(), env={}, cache_dir=self.dir).budget.max_calls, 50)

    def test_missing_key_makes_no_request(self):
        c = self.client(key=None)
        with self.assertRaises(SparkError):
            c.ask([{"role": "user", "content": "q"}])
        self.assertEqual(self.post.calls, [])

    def test_http_errors_raise_and_are_not_cached_or_retried(self):
        c = self.client(FakeResponse(429, {"error": {"message": "slow down", "type": "rate_limit"}}))
        with self.assertRaisesRegex(SparkError, "429"):
            c.ask([{"role": "user", "content": "q"}])
        self.assertEqual(len(self.post.calls), 1)
        self.assertFalse(list(self.dir.glob("*.json.cache")))

    def test_reasoning_that_eats_the_whole_budget_is_an_error_not_an_empty_answer(self):
        # Oct 29, live: max_completion_tokens 400 at reasoning "low" -> 398 reasoning tokens, content "",
        # finish_reason "length", on all 4 calls. That must not be cached or passed on as an answer.
        c = self.client(reply(content="", completion=400, reasoning=398, finish="length"), reply("fixed"))
        with self.assertRaisesRegex(SparkError, "cut off"):
            c.ask([{"role": "user", "content": "q"}])
        self.assertEqual(c.ask([{"role": "user", "content": "q"}]).text, "fixed")   # not served from cache
        self.assertEqual(len(self.post.calls), 2)

    def test_a_cut_off_structured_reply_says_cut_off_not_bad_json(self):
        c = self.client(reply(content="", completion=400, reasoning=398, finish="length"))
        with self.assertRaisesRegex(SparkError, "cut off"):
            c.ask([{"role": "user", "content": "q"}], json_schema={"name": "A", "schema": {"type": "object"}})

    def test_defaults_leave_room_to_answer(self):
        c = self.client(reply())
        c.ask([{"role": "user", "content": "q"}])
        body = self.post.calls[0]["json"]
        self.assertEqual(body["reasoning_effort"], "minimal")
        self.assertGreaterEqual(body["max_completion_tokens"], 2048)

    def test_logs_the_content_part_types_sent_never_the_bytes(self):
        c = self.client(reply())
        with self.assertLogs("knowforge.spark", level="INFO") as logs:
            c.ask([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is this?"}],
                  image=np.zeros((20, 30, 3), np.uint8))
        out = "\n".join(logs.output)
        self.assertIn("content parts: system[text] user[text, image_url (image/jpeg", out)
        self.assertNotIn("base64,", out)

    def test_key_never_in_repr_or_logs(self):
        c = self.client(reply())
        self.assertNotIn(FAKE_KEY, repr(c))
        with self.assertLogs("knowforge.spark", level="INFO") as logs:
            c.ask([{"role": "user", "content": "q"}])
        self.assertNotIn(FAKE_KEY, "\n".join(logs.output))
        self.assertRegex("\n".join(logs.output), r"muse-spark-1\.3 .*s, prompt 812 \(cached 0\), completion 95 "
                                                 r"\(reasoning 40\), call 1/50 today, \$0\.\d+")


if __name__ == "__main__":
    unittest.main()
