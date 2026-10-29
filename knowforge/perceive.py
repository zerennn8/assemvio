"""SAM 3.1 segmentation through Meta's hosted API: segment(image, prompts) -> [observe.Detection].

Written from the official docs (Oct 28, 2026):
  https://dev.meta.ai/docs/sam/overview, https://dev.meta.ai/docs/sam/segmenting,
  https://dev.meta.ai/docs/sam/reading-segmentation, https://dev.meta.ai/docs/sam/client-libraries,
  https://dev.meta.ai/docs/pricing-rate-limits
POST https://api.meta.ai/v1/responses (Responses API), model "sam-3.1", Bearer key (the same key as the rest
of the API: META_API_KEY in .env). One user message: an input_text part holding ONE concept noun phrase
(lists return zero matches, so each prompt is its own request) and an input_image part as a base64 data URL.
metadata include_confidence "true" adds the 0-1 score `c`. The reply is streamed output text in SAM's record
markup; Meta's parser (pip meta-sam-parser) reads it. Each mask is a box-local raster, possibly smaller than
its box, so it is scaled onto the box's source-pixel bounds.

Pricing: $2.50 per 1,000 images, billed per request. Order inside SamClient: JPEG -> cache -> key -> budget ->
request, so only a real request spends a call. SamClient._request is the only code that touches the network:
local weights can replace SamClient without changing segment()'s callers.
"""
import asyncio
import base64
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from meta_sam_parser import (ResponsesStreamError, decode_mask_to_raster, image_segmentation_format,
                             parse_responses_stream)

from .observe import Detection
from .voice.budget import BudgetExceeded

URL = "https://api.meta.ai/v1/responses"
MODEL = "sam-3.1"
KEY_ENV, BUDGET_ENV = "META_API_KEY", "MAX_API_CALLS"
PROMPTS = ("wire", "battery holder", "resistor", "LED")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / "cache" / "sam"     # gitignored: responses and the daily call ledger
JPEG_QUALITY = 95                          # the docs show PNG; JPEG is what we send (smaller upload)
TIMEOUT_S = 120


class PerceiveError(Exception):
    pass


def cache_key(jpeg, prompt):
    return hashlib.sha256(jpeg + b"\0" + prompt.encode() + b"\0" + MODEL.encode()).hexdigest()


class DailyBudget:
    """Paid-call cap per calendar day, kept in a JSON ledger {date: calls} so restarts don't reset it.
    spend() runs before the request: a request the server rejects may still be billed."""

    def __init__(self, max_calls, ledger, today=lambda: date.today().isoformat()):
        self.max_calls, self.ledger, self.today = max_calls, Path(ledger), today

    def _read(self):
        return json.loads(self.ledger.read_text()) if self.ledger.is_file() else {}

    @property
    def used(self):
        return self._read().get(self.today(), 0)

    def spend(self, what="API call"):
        data = self._read()
        used = data.get(self.today(), 0)
        if used >= self.max_calls:
            raise BudgetExceeded(f"{what} refused: {used} of {self.max_calls} calls already used today "
                                 f"({BUDGET_ENV} in .env)")
        data[self.today()] = used + 1
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps(data, indent=1) + "\n")


def _events_for(text):
    """The stream events for an already complete output text, so cached replies go through the same parser."""
    lane = {"item_id": "cached", "output_index": 0, "content_index": 0}
    return [dict(type="response.output_text.done", text=text, **lane), {"type": "response.completed"}]


def _parse(events):
    async def source():
        for e in events:
            yield e

    async def run():
        stream = parse_responses_stream(source(), image_segmentation_format())
        async for _ in stream:
            pass
        return await stream.final_result()
    try:
        return asyncio.run(run())
    except ResponsesStreamError as e:
        raise PerceiveError(f"SAM 3.1 stream: {e}")


def _detections(result, prompt, shape):
    """Full-size bool masks, one Detection per mask record. Score: the mask's c, else its box's."""
    h, w = shape
    box_c = {r.object_id: r.confidence for r in result.records if r.kind == "box"}
    out = []
    for r in result.records:
        if r.kind != "mask":
            continue
        raster = np.frombuffer(decode_mask_to_raster(r.mask), np.uint8).reshape(r.mask.height, r.mask.width)
        b = r.bounds
        l, t, rt, bt = (int(round(v)) for v in (b.left, b.top, b.right, b.bottom))
        if (rt - l, bt - t) != (r.mask.width, r.mask.height):
            raster = cv2.resize(raster, (rt - l, bt - t), interpolation=cv2.INTER_NEAREST)
        mask = np.zeros((h, w), bool)
        x0, y0, x1, y1 = max(l, 0), max(t, 0), min(rt, w), min(bt, h)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = raster[y0 - t:y1 - t, x0 - l:x1 - l] > 0
        score = r.confidence if r.confidence is not None else box_c.get(r.object_id)
        if score is None:
            print(f"WARNING: sam-3.1 {prompt!r} object {r.object_id} came back without a confidence; using 1.0")
            score = 1.0
        out.append(Detection(prompt, mask, float(score)))
    return out


class SamClient:
    def __init__(self, post=None, env=None, cache_dir=DEFAULT_CACHE, today=None, clock=time.monotonic):
        if env is None:
            from dotenv import load_dotenv     # keys and the budget come from .env only
            load_dotenv(ROOT / ".env")
            env = os.environ
        self._env, self._post, self.cache_dir, self.clock = env, post, Path(cache_dir), clock
        self.budget = DailyBudget(int(env.get(BUDGET_ENV, 0) or 0), self.cache_dir / "calls.json",
                                  **({"today": today} if today else {}))
        self.latencies = []    # seconds, one per real request this process

    def __repr__(self):
        return f"SamClient(model={MODEL!r}, calls today={self.budget.used}/{self.budget.max_calls})"

    def segment(self, image, prompts=PROMPTS):
        """image: BGR (the warped, paper-normalized board). One request per prompt; cached per (JPEG, prompt)."""
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise PerceiveError("could not encode the image as JPEG")
        jpeg = buf.tobytes()
        dets = []
        for prompt in prompts:
            cached = self.cache_dir / f"{cache_key(jpeg, prompt)}.json"
            if cached.is_file():
                text = json.loads(cached.read_text(encoding="utf-8"))["output_text"]
                result = _parse(_events_for(text))
                found = _detections(result, prompt, image.shape[:2])
                print(f"sam-3.1 {prompt!r}: cache hit, {len(found)} mask(s), 0 calls")
            else:
                result, latency = self._request(jpeg, prompt)
                found = _detections(result, prompt, image.shape[:2])
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps({"model": MODEL, "prompt": prompt, "latency_s": round(latency, 3),
                                              "output_text": result.raw_output}), encoding="utf-8")
                print(f"sam-3.1 {prompt!r}: {latency:.2f} s, {len(found)} mask(s), "
                      f"call {self.budget.used}/{self.budget.max_calls} today")
            dets += found
        return dets

    def _key(self):
        key = self._env.get(KEY_ENV)
        if not key:
            raise PerceiveError(f"no API key: put {KEY_ENV} in .env")
        return key

    def _request(self, jpeg, prompt):
        """The one network call: POST /v1/responses, streamed. Returns (parsed result, seconds)."""
        key = self._key()
        self.budget.spend(f"sam-3.1 {prompt!r}")
        post = self._post
        if post is None:
            import requests
            post = requests.post
        body = {"model": MODEL, "stream": True, "metadata": {"include_confidence": "true"},
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image",
                     "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}]}]}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
        t0 = self.clock()
        try:
            r = post(URL, headers=headers, json=body, stream=True, timeout=TIMEOUT_S)
        except Exception as e:     # message only, never the request: it holds the key
            raise PerceiveError(f"sam-3.1 request failed: {type(e).__name__}")
        try:
            if r.status_code != 200:
                raise PerceiveError(f"sam-3.1 returned HTTP {r.status_code}: {str(r.text)[:300].replace(key, '***')}")
            events = []
            for line in r.iter_lines(decode_unicode=True):
                line = line.decode() if isinstance(line, bytes) else line
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data and data != "[DONE]":
                        events.append(json.loads(data))
        finally:
            r.close()
        result = _parse(events)
        latency = self.clock() - t0
        self.latencies.append(latency)
        return result, latency


_client = None


def segment(image, prompts=PROMPTS):
    """[Detection(label=prompt, mask=bool HxW, score)] for the BGR image. The only entry point to SAM."""
    global _client
    if _client is None:
        _client = SamClient()
    return _client.segment(image, prompts)


PALETTE = [(0, 200, 255), (255, 0, 200), (0, 255, 0), (255, 128, 0), (128, 0, 255), (0, 128, 255)]


def save_overlay(image, detections, path):
    """The image with each mask tinted (50%), outlined, and labeled "prompt score". PNG at `path`."""
    out = image.copy()
    for i, d in enumerate(detections):
        color = np.array(PALETTE[i % len(PALETTE)], np.float64)
        out[d.mask] = (0.5 * out[d.mask] + 0.5 * color).astype(np.uint8)
        contours, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, PALETTE[i % len(PALETTE)], 1)
        ys, xs = np.nonzero(d.mask)
        if len(xs):
            cv2.putText(out, f"{d.label} {d.score:.2f}", (int(xs.min()), max(12, int(ys.min()) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, PALETTE[i % len(PALETTE)], 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)
    return path
