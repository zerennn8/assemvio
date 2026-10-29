"""perceive: SAM 3.1 over Meta's hosted Responses API. Fakes only: no network, no key, no paid call."""
import base64
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from meta_sam_parser._mask_codec import _encode_raster   # the official encoder, to make valid fake payloads

from knowforge import perceive
from knowforge.observe import Detection
from knowforge.perceive import DailyBudget, PerceiveError, SamClient
from knowforge.voice.budget import BudgetExceeded

FAKE_KEY = "test-key-not-real-0123456789"


def record(obj_id, box, raster, frame_wh, c=0.9):
    """One API record: <id><|box ...|><|mask ...|>, box inclusive (x1, y1, x2, y2) in source px."""
    h, w = raster.shape
    payload = _encode_raster([int(v) for v in raster.ravel()], w, h)
    x1, y1, x2, y2 = box
    return (f"{obj_id}<|box;x1={x1};y1={y1};x2={x2};y2={y2};w={frame_wh[0]};h={frame_wh[1]};c={c}|>"
            f"<|mask;x=0;y=0;c={c};data={h},{w},{payload}|>")


def sse(text):
    """The streamed events for one output text, as server-sent-event lines."""
    lane = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    events = [dict(type="response.output_text.delta", delta=text, **lane),
              dict(type="response.output_text.done", text=text, **lane),
              {"type": "response.completed", "response": {"status": "completed"}}]
    lines = []
    for e in events:
        lines += [f"event: {e['type']}", "data: " + json.dumps(e), ""]
    return lines


class FakeResponse:
    def __init__(self, lines, status_code=200, text=""):
        self.lines, self.status_code, self.text = lines, status_code, text

    def iter_lines(self, decode_unicode=False):
        yield from self.lines

    def close(self):
        pass


class FakePost:
    """Stands in for requests.post. reply(prompt) -> output text for that prompt."""
    def __init__(self, reply, status_code=200, body=""):
        self.reply, self.status_code, self.body, self.calls = reply, status_code, body, []

    def __call__(self, url, headers=None, json=None, stream=False, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "stream": stream})
        if self.status_code != 200:
            return FakeResponse([], self.status_code, self.body)
        prompt = json["input"][0]["content"][0]["text"]
        return FakeResponse(sse(self.reply(prompt)))


def board_image(w=200, h=120):
    img = np.full((h, w, 3), 190, np.uint8)
    img[40:50, 30:150] = (40, 40, 200)
    return img


def one_wire(prompt):
    """A 'wire' at x 30..149, y 40..49, sent as a half-resolution raster (the API's masks are smaller than the box)."""
    if prompt != "wire":
        return ""
    return "<0f>" + record(0, (30, 40, 149, 49), np.ones((5, 60), np.uint8), (200, 120), c=0.83)


def capture(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = {"META_API_KEY": FAKE_KEY, "MAX_API_CALLS": "20"}
        self.clock = iter(float(t) for t in range(0, 1000, 2))     # every request takes 2 s

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, post, env=None, today="2026-10-28"):
        return SamClient(post=post, env=self.env if env is None else env, cache_dir=self.dir / "cache",
                         today=lambda: today, clock=lambda: next(self.clock))


class RequestTest(Base):
    def test_one_request_per_prompt_in_the_documented_shape(self):
        post = FakePost(lambda p: "")
        capture(self.client(post).segment, board_image(), ["wire", "LED"])
        self.assertEqual(len(post.calls), 2)          # one concept per request (dev.meta.ai/docs/sam/segmenting)
        c = post.calls[0]
        self.assertEqual(c["url"], "https://api.meta.ai/v1/responses")
        self.assertEqual(c["headers"]["Authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(c["headers"]["Accept"], "text/event-stream")
        body = c["json"]
        self.assertEqual(body["model"], "sam-3.1")
        self.assertTrue(body["stream"])
        self.assertEqual(body["metadata"], {"include_confidence": "true"})
        parts = body["input"][0]["content"]
        self.assertEqual((body["input"][0]["type"], body["input"][0]["role"]), ("message", "user"))
        self.assertEqual(parts[0], {"type": "input_text", "text": "wire"})
        self.assertEqual(parts[1]["type"], "input_image")
        self.assertTrue(parts[1]["image_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(post.calls[1]["json"]["input"][0]["content"][0]["text"], "LED")

    def test_the_image_is_sent_as_jpeg_of_the_given_crop(self):
        post = FakePost(lambda p: "")
        img = board_image()
        capture(self.client(post).segment, img, ["wire"])
        b64 = post.calls[0]["json"]["input"][0]["content"][1]["image_url"].split(",", 1)[1]
        sent = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(sent.shape, img.shape)
        self.assertLess(np.abs(sent.astype(int) - img).mean(), 3)

    def test_default_prompts(self):
        self.assertEqual(perceive.PROMPTS, ("wire", "battery holder", "resistor", "LED"))


class DecodeTest(Base):
    def test_masks_come_back_full_size_scaled_onto_their_box_with_label_and_score(self):
        dets, _ = capture(self.client(FakePost(one_wire)).segment, board_image(), ["wire", "LED"])
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertIsInstance(d, Detection)
        self.assertEqual(d.label, "wire")
        self.assertAlmostEqual(d.score, 0.83)
        self.assertEqual(d.mask.shape, (120, 200))
        self.assertEqual(d.mask.dtype, bool)
        ys, xs = np.nonzero(d.mask)
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (30, 149, 40, 49))
        self.assertEqual(int(d.mask.sum()), 120 * 10)

    def test_several_objects_for_one_prompt(self):
        def two(prompt):
            return ("<0f>" + record(0, (0, 0, 9, 9), np.ones((10, 10), np.uint8), (200, 120)) + ","
                    + record(1, (50, 50, 59, 59), np.ones((10, 10), np.uint8), (200, 120), c=0.4))
        dets, _ = capture(self.client(FakePost(two)).segment, board_image(), ["wire"])
        self.assertEqual([round(d.score, 2) for d in dets], [0.9, 0.4])
        self.assertTrue(dets[1].mask[55, 55] and not dets[1].mask[5, 5])

    def test_zero_matches_is_an_empty_list(self):
        dets, _ = capture(self.client(FakePost(lambda p: "")).segment, board_image(), ["resistor"])
        self.assertEqual(dets, [])

    def test_a_failed_stream_is_an_error(self):
        class Failing(FakePost):
            def __call__(self, url, **k):
                self.calls.append(k)
                return FakeResponse(["data: " + json.dumps({"type": "response.failed",
                                                             "response": {"error": {"message": "boom"}}})])
        with self.assertRaisesRegex(PerceiveError, "boom"):
            capture(self.client(Failing(None)).segment, board_image(), ["wire"])


class CacheTest(Base):
    def test_a_repeat_costs_zero_calls(self):
        post = FakePost(one_wire)
        c = self.client(post)
        first, _ = capture(c.segment, board_image(), ["wire"])
        again, out = capture(c.segment, board_image(), ["wire"])
        self.assertEqual(len(post.calls), 1)
        self.assertEqual(c.budget.used, 1)
        self.assertIn("cache", out)
        self.assertTrue(np.array_equal(first[0].mask, again[0].mask))

    def test_cache_survives_a_new_client_and_is_per_prompt(self):
        capture(self.client(FakePost(one_wire)).segment, board_image(), ["wire"])
        post = FakePost(one_wire)
        capture(self.client(post).segment, board_image(), ["wire", "LED"])
        self.assertEqual([c["json"]["input"][0]["content"][0]["text"] for c in post.calls], ["LED"])

    def test_a_different_image_is_a_miss(self):
        post = FakePost(one_wire)
        c = self.client(post)
        capture(c.segment, board_image(), ["wire"])
        other = board_image()
        other[0, 0] = (0, 0, 0)
        capture(c.segment, other, ["wire"])
        self.assertEqual(len(post.calls), 2)

    def test_cache_key_is_sha256_of_jpeg_bytes_and_prompt(self):
        import hashlib
        jpeg = b"\xff\xd8 fake jpeg"
        self.assertEqual(perceive.cache_key(jpeg, "wire"),
                         hashlib.sha256(jpeg + b"\0wire\0sam-3.1").hexdigest())


class BudgetTest(Base):
    def test_no_budget_in_env_means_no_calls(self):
        post = FakePost(one_wire)
        with self.assertRaises(BudgetExceeded):
            capture(self.client(post, env={"META_API_KEY": FAKE_KEY}).segment, board_image(), ["wire"])
        self.assertEqual(post.calls, [])

    def test_refuses_past_max_api_calls(self):
        post = FakePost(lambda p: "")
        env = dict(self.env, MAX_API_CALLS="2")
        with self.assertRaisesRegex(BudgetExceeded, "2 of 2"):
            capture(self.client(post, env=env).segment, board_image(), ["a", "b", "c"])
        self.assertEqual(len(post.calls), 2)

    def test_the_count_is_per_day_and_survives_a_restart(self):
        env = dict(self.env, MAX_API_CALLS="1")
        capture(self.client(FakePost(lambda p: ""), env=env).segment, board_image(), ["a"])
        post = FakePost(lambda p: "")
        with self.assertRaises(BudgetExceeded):
            capture(self.client(post, env=env).segment, board_image(), ["b"])
        self.assertEqual(post.calls, [])
        capture(self.client(post, env=env, today="2026-10-29").segment, board_image(), ["b"])
        self.assertEqual(len(post.calls), 1)

    def test_daily_budget_ledger(self):
        b = DailyBudget(3, self.dir / "ledger.json", today=lambda: "2026-10-28")
        b.spend()
        b.spend()
        self.assertEqual(DailyBudget(3, self.dir / "ledger.json", today=lambda: "2026-10-28").used, 2)

    def test_cache_hits_need_no_budget_and_no_key(self):
        capture(self.client(FakePost(one_wire)).segment, board_image(), ["wire"])
        post = FakePost(one_wire)
        dets, _ = capture(self.client(post, env={}).segment, board_image(), ["wire"])
        self.assertEqual((len(dets), post.calls), (1, []))


class ErrorTest(Base):
    def test_no_key_is_an_error_before_any_call_or_spend(self):
        post = FakePost(one_wire)
        c = self.client(post, env={"MAX_API_CALLS": "5"})
        with self.assertRaisesRegex(PerceiveError, "META_API_KEY"):
            capture(c.segment, board_image(), ["wire"])
        self.assertEqual((post.calls, c.budget.used), ([], 0))

    def test_http_error_never_shows_the_key(self):
        post = FakePost(None, status_code=401, body=f"bad token {FAKE_KEY}")
        with self.assertRaises(PerceiveError) as e:
            capture(self.client(post).segment, board_image(), ["wire"])
        self.assertIn("401", str(e.exception))
        self.assertNotIn(FAKE_KEY, str(e.exception))


class LogAndOverlayTest(Base):
    def test_latency_is_logged_per_call(self):
        c = self.client(FakePost(one_wire))
        _, out = capture(c.segment, board_image(), ["wire"])
        self.assertRegex(out, r"sam-3\.1 'wire': 2\.00 s, 1 mask")
        self.assertIn("call 1/20 today", out)
        self.assertEqual(c.latencies, [2.0])

    def test_overlay_png_is_the_image_size_with_masks_drawn(self):
        img = board_image()
        dets, _ = capture(self.client(FakePost(one_wire)).segment, img, ["wire"])
        path = self.dir / "overlay.png"
        perceive.save_overlay(img, dets, path)
        out = cv2.imread(str(path))
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out[45, 90], img[45, 90]))    # tinted inside the mask
        self.assertTrue(np.array_equal(out[100, 10], img[100, 10]))   # untouched outside


if __name__ == "__main__":
    unittest.main()
