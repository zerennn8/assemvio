"""Muse Spark 1.3 (Standard mode) through Meta's Chat Completions API: ask(messages, image, json_schema).

Written from the official docs (Oct 29, 2026):
  https://dev.meta.ai/docs/models                                         model IDs: "muse-spark-1.3" is Standard;
                                                                          "muse-spark-1.3-contributor" is not used
  https://dev.meta.ai/docs/api-reference/chat-completions/create-chat-completion   POST /v1/chat/completions, Bearer
  https://dev.meta.ai/docs/api-reference/chat-completions/schemas         image_url parts (base64 data URL ok),
                                                                          max_completion_tokens, reasoning_effort,
                                                                          usage + *_tokens_details
  https://dev.meta.ai/docs/structured-output                              response_format json_schema -> JSON string
  https://dev.meta.ai/docs/pricing-rate-limits                            $1.25 / 1M in, $0.15 / 1M cached in,
                                                                          $4.25 / 1M out; 3,000 RPM
  https://dev.meta.ai/docs/error-handling                                 400-413 don't retry; 429/500/503 may

Order inside ask(): build the body -> cache (sha256 of the body) -> key -> budget -> request, so only a real
request spends a call. No automatic retries: every request sent is counted against the ledger, and with a
small budget the caller should decide whether a 429/5xx is worth another call. The key is read from .env
(META_API_KEY, the same key as SAM) and only ever goes into the Authorization header.

Spark explains and words things; it never decides a verdict (CLAUDE.md: code decides, models judge and explain).
"""
import base64
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .budget import DailyBudget, check_enabled, effective_cap

log = logging.getLogger("assemvio.spark")

URL = "https://api.meta.ai/v1/chat/completions"
MODEL = "muse-spark-1.3"
KEY_ENV = "META_API_KEY"
MAX_CALLS = 50                    # Spark's own daily cap, separate from SAM's MAX_API_CALLS (builder: 50 for rehearsals)
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / "cache" / "spark"   # gitignored: replies and the daily ledger
PRICE_IN, PRICE_CACHED, PRICE_OUT = 1.25e-6, 0.15e-6, 4.25e-6   # $ per token, Standard pay-as-you-go
# max_completion_tokens counts reasoning tokens too. Oct 29, live: 400 at reasoning "low" gave 398 reasoning
# tokens and empty content (finish_reason "length") on all 4 calls. "minimal" reasoning + 2048 leaves room;
# worst case 2048 x $4.25/1M = $0.0087 per call.
MAX_COMPLETION_TOKENS = 2048
REASONING_EFFORT = "minimal"
JPEG_QUALITY = 90
TIMEOUT_S = 60


class SparkError(Exception):
    pass


@dataclass
class Reply:
    text: str
    data: object = None                 # parsed JSON when a json_schema was given
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    cost_usd: float = 0.0
    cached: bool = False


def _cost(usage):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    prompt = usage.get("prompt_tokens", 0) or 0
    return (prompt - cached) * PRICE_IN + cached * PRICE_CACHED + (usage.get("completion_tokens", 0) or 0) * PRICE_OUT


def _with_image(messages, image):
    """Copy of messages with the image (BGR array or JPEG/PNG bytes) appended to the last user message."""
    if isinstance(image, (bytes, bytearray)):
        data, mime = bytes(image), "image/png" if bytes(image[:4]) == b"\x89PNG" else "image/jpeg"
    else:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise SparkError("could not encode the image as JPEG")
        data, mime = buf.tobytes(), "image/jpeg"
    part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
    out = [dict(m) for m in messages]
    last = max(i for i, m in enumerate(out) if m["role"] == "user")
    content = out[last]["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    out[last]["content"] = parts + [part]
    return out


def _parts_summary(messages):
    """'system[text] user[text, image_url (image/jpeg, 12.3 kB)]': what was sent, never the bytes."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append(f"{m['role']}[text]")
            continue
        kinds = []
        for part in c:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                head, _, b64 = url.partition(",")
                kinds.append(f"image_url ({head[5:].split(';')[0]}, {len(b64) * 3 / 4 / 1000:.1f} kB)"
                             if url.startswith("data:") else "image_url (url)")
            else:
                kinds.append(part.get("type", "?"))
        out.append(f"{m['role']}[{', '.join(kinds)}]")
    return " ".join(out)


class SparkClient:
    def __init__(self, post=None, env=None, cache_dir=DEFAULT_CACHE, max_calls=MAX_CALLS, today=None,
                 clock=time.monotonic):
        if env is None:
            from dotenv import load_dotenv     # keys come from .env only
            load_dotenv(ROOT / ".env")
            env = os.environ
        self._env, self._post, self.cache_dir, self.clock = env, post, Path(cache_dir), clock
        self.budget = DailyBudget(effective_cap("spark", max_calls, env), self.cache_dir / "calls.json", **({"today": today} if today else {}))

    def __repr__(self):
        return f"SparkClient(model={MODEL!r}, calls today={self.budget.used}/{self.budget.max_calls})"

    def ask(self, messages, image=None, json_schema=None, max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT):
        """Reply for a Chat Completions request. json_schema: {"name", "schema"} -> Reply.data is the parsed JSON."""
        body = {"model": MODEL, "messages": _with_image(messages, image) if image is not None else messages,
                "max_completion_tokens": max_completion_tokens, "reasoning_effort": reasoning_effort}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": json_schema}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cached = self.cache_dir / f"{key}.json.cache"
        log.info("%s content parts: %s", MODEL, _parts_summary(body["messages"]))
        if cached.is_file():
            entry = json.loads(cached.read_text(encoding="utf-8"))
            log.info("%s: cache hit %s, 0 calls", MODEL, key[:12])
            return self._reply(entry["response"], json_schema, entry.get("latency_s", 0.0), cached=True)

        check_enabled(f"{MODEL} call", self._env)
        api_key = self._env.get(KEY_ENV)
        if not api_key:
            raise SparkError(f"{KEY_ENV} is not set in .env; not calling Muse Spark")
        self.budget.spend(f"{MODEL} call")
        post = self._post
        if post is None:
            import requests
            post = requests.post
        t0 = self.clock()
        resp = post(URL, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=body, timeout=TIMEOUT_S)
        latency = self.clock() - t0
        if resp.status_code != 200:
            try:
                msg = resp.json()["error"]["message"]
            except Exception:
                msg = (resp.text or "")[:300]
            raise SparkError(f"{MODEL} HTTP {resp.status_code}: {msg}")
        data = resp.json()
        try:   # checked before parsing, so a cut-off structured reply says so instead of "bad JSON"
            choice = data["choices"][0]
            cut_off = not (choice["message"]["content"] or "").strip() and choice.get("finish_reason") == "length"
        except (KeyError, IndexError, TypeError):
            cut_off = False
        if cut_off:
            u = data.get("usage") or {}
            raise SparkError(f"{MODEL} reply cut off: max_completion_tokens {max_completion_tokens} spent "
                             f"({(u.get('completion_tokens_details') or {}).get('reasoning_tokens', '?')} on "
                             f"reasoning) before any text; not cached")
        reply = self._reply(data, json_schema, latency, cached=False)   # parse before caching: bad JSON isn't kept
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"response": data, "latency_s": round(latency, 3)}), encoding="utf-8")
        u = reply.usage
        log.info("%s %.2f s, prompt %d (cached %d), completion %d (reasoning %d), call %d/%d today, $%.5f", MODEL,
                 latency, u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                 u.get("completion_tokens", 0), (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                 self.budget.used, self.budget.max_calls, reply.cost_usd)
        return reply

    def _reply(self, data, json_schema, latency, cached):
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise SparkError(f"unexpected reply shape: {e!r}") from e
        parsed = None
        if json_schema is not None:
            try:
                parsed = json.loads(text)
            except ValueError as e:
                raise SparkError(f"reply is not the JSON the schema asked for: {text[:200]!r}") from e
        usage = data.get("usage") or {}
        return Reply(text, parsed, usage, latency, 0.0 if cached else _cost(usage), cached)


_client = None


def ask(messages, image=None, json_schema=None, **kw):
    """Module-level ask() on one shared client (one ledger, one cache)."""
    global _client
    if _client is None:
        _client = SparkClient()
    return _client.ask(messages, image=image, json_schema=json_schema, **kw)
