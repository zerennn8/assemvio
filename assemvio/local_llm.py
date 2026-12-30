"""The language model: an open-weight model on this computer, through Ollama. Nothing leaves the machine.

    ask(messages, image=None, json_schema=None) -> Reply(.text, .data)

Used for three things: narration -> plan (compile_text), a worker's typed question about the last look (answer),
and the two sentences on a shift report. It explains and words things; it never decides a verdict.

Default model: Qwen3.5 9B (Apache-2.0, reads images, a 6.6 GB download). ASSEMVIO_LLM_MODEL names any other Ollama
model; answers about the picture need one that reads images. Setup: docs/LOCAL_MODEL.md.
json_schema goes to Ollama's `format`, which constrains decoding to that schema.
"""
import base64
import json
import logging
import threading
from dataclasses import dataclass
from time import perf_counter

import cv2
import requests

from . import config_env

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_THINK = "off"   # these are short, constrained answers: thinking only makes the worker wait
TIMEOUT_S = 600         # the first call loads the model from disk
JPEG_QUALITY = 90
KEEP_ALIVE = "1h"       # Ollama's default unloads the model after 5 idle minutes, mid-shift

log = logging.getLogger("assemvio.local_llm")


class LocalModelError(RuntimeError):
    pass


def think_value(text):
    """Ollama's `think` from a setting: low/medium/high stay strings, true/on and false/off become booleans,
    "default" (or empty) is None: send nothing, the model decides. Docs: docs.ollama.com/capabilities/thinking."""
    word = str(text).strip().lower()
    if word in ("", "default", "none", "null"):
        return None
    if word in ("true", "on", "yes"):
        return True
    if word in ("false", "off", "no"):
        return False
    return word


@dataclass
class Reply:
    text: str
    data: object = None        # parsed JSON when a json_schema was given and the text parses
    latency_s: float = 0.0
    tok_per_s: float = 0.0     # Ollama's eval_count / eval_duration: generation speed
    prompt_tokens: int = 0


def _with_image(messages, image):
    """Copy of messages with the image (BGR array, or JPEG/PNG bytes) on the last user message, as Ollama wants it."""
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
    else:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise LocalModelError("could not encode the image as JPEG")
        data = buf.tobytes()
    out = [dict(m) for m in messages]
    last = max(i for i, m in enumerate(out) if m["role"] == "user")
    out[last]["images"] = [base64.b64encode(data).decode("ascii")]
    return out


class LocalModel:
    """Settings are read when it is made. An argument wins over its environment variable."""

    def __init__(self, model=None, url=None, gpu_layers=None, post=None, timeout=TIMEOUT_S, think=None):
        self.model = model or config_env.get("ASSEMVIO_LLM_MODEL", DEFAULT_MODEL)
        self.url = (url or config_env.get("ASSEMVIO_OLLAMA_URL", DEFAULT_URL)).rstrip("/") + "/api/chat"
        layers = gpu_layers if gpu_layers is not None else config_env.get("ASSEMVIO_LLM_GPU_LAYERS")
        self.gpu_layers = int(layers) if layers not in (None, "") else None
        self.think = think_value(think if think is not None else config_env.get("ASSEMVIO_LLM_THINK", DEFAULT_THINK))
        self.post, self.timeout = post, timeout

    def __call__(self, messages, image=None, json_schema=None):
        options = {"temperature": 0}   # same input, same answer
        if self.gpu_layers is not None:
            options["num_gpu"] = self.gpu_layers   # layers on the GPU; the rest run on the CPU
        body = {"model": self.model, "messages": messages if image is None else _with_image(messages, image),
                "stream": False, "options": options, "keep_alive": KEEP_ALIVE}
        if self.think is not None:
            body["think"] = self.think   # a request field, not an entry of options
        if json_schema is not None:
            body["format"] = json_schema["schema"]
        post = self.post or requests.post
        started = perf_counter()
        try:
            r = post(self.url, json=body, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise LocalModelError(f"no Ollama at {self.url}: start it with `ollama serve`") from e
        except requests.Timeout as e:
            raise LocalModelError(f"Ollama took over {self.timeout} s") from e
        if r.status_code == 404:
            raise LocalModelError(f"Ollama doesn't have {self.model}: run `ollama pull {self.model}`")
        if r.status_code != 200:
            raise LocalModelError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        out = r.json()
        text = out.get("message", {}).get("content", "")
        data = None
        if json_schema is not None:
            try:
                data = json.loads(text)
            except ValueError:
                data = None   # compile_plan re-parses the text and raises CompileError with it
        ns = out.get("eval_duration") or 0
        return Reply(text, data, perf_counter() - started, out.get("eval_count", 0) / (ns / 1e9) if ns else 0.0,
                     out.get("prompt_eval_count", 0))


def warm(model=None):
    """Load the model into memory (Ollama: a chat with no messages). A cold first call took 131 s on the Assemvio
    laptop, and a question shares the wire checks' queue, so it is done before anyone asks. Never raises: without
    the model the checks still work. True if it loaded."""
    try:
        reply = (model or LocalModel())([])
    except Exception as e:
        log.warning("language model not ready, so questions get \"not sure\": %s", e)
        return False
    log.info("language model ready (%.0f s to load)", reply.latency_s)
    return True


def warm_in_background():
    """warm() on its own thread, so neither the window nor the wire checks wait for it."""
    t = threading.Thread(target=warm, name="assemvio-warm", daemon=True)
    t.start()
    return t


def ask(messages, image=None, json_schema=None):
    """One call to the configured local model."""
    config_env.load()
    return LocalModel()(messages, image=image, json_schema=json_schema)
