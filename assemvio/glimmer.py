"""Muse Glimmer (Meta's open-weight model, Apache-2.0) through a local Ollama, as compile_plan's backend.

    ASSEMVIO_COMPILER=glimmer   compile_plan asks the local model (free, offline, slower)
    ASSEMVIO_COMPILER=spark     (default) compile_plan asks Muse Spark (paid, budgeted)

Same call shape as spark.ask (messages, image=None, json_schema=None) -> reply with .text and .data, so
compile_plan's schema check, canonical form and board check (Plan.from_dict) run unchanged on its answer.
json_schema goes to Ollama's `format`, which constrains decoding to that schema. Setup: docs/GLIMMER.md.
Text only: the compiler sends no image, and an image is refused rather than silently dropped.
"""
import json
from dataclasses import dataclass
from time import perf_counter

import requests

from . import config_env

COMPILER_ENV = "ASSEMVIO_COMPILER"
THINK_ENV = "ASSEMVIO_GLIMMER_THINK"
DEFAULT_THINK = "low"   # a compile is a short, constrained answer: little reasoning keeps the tok/s for the plan
URL = config_env.get("ASSEMVIO_OLLAMA_URL", "http://localhost:11434") + "/api/chat"
DEFAULT_MODEL = "muse-glimmer:30b-q4_K_M"   # Ollama library tag, ~17 GB (checked 2026-10-29)
TIMEOUT_S = 600   # the first call loads 17 GB from disk, and a partly offloaded 30B writes a few tok/s


class GlimmerError(RuntimeError):
    pass


def think_value(text):
    """Ollama's `think` from a setting: low/medium/high stay strings (a level the model lists in /api/show),
    true/on and false/off become booleans, "default" (or empty) is None: send nothing, the model decides.
    Docs: docs.ollama.com/capabilities/thinking. A level the model doesn't have falls back to its default."""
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
    tok_per_s: float = 0.0     # Ollama's eval_count / eval_duration: generation speed, for docs/GLIMMER.md


class OllamaAsk:
    def __init__(self, model=None, url=URL, gpu_layers=None, post=None, timeout=TIMEOUT_S, think=None):
        self.model = model or config_env.get("ASSEMVIO_GLIMMER_MODEL", DEFAULT_MODEL)
        env_layers = config_env.get("ASSEMVIO_GLIMMER_GPU_LAYERS")
        self.gpu_layers = gpu_layers if gpu_layers is not None else (int(env_layers) if env_layers else None)
        self.url, self.post, self.timeout = url, post, timeout
        # the argument wins over ASSEMVIO_GLIMMER_THINK, which wins over the default ("low"); "default" sends nothing
        self.think = think_value(think if think is not None else config_env.get(THINK_ENV, DEFAULT_THINK))

    def __call__(self, messages, image=None, json_schema=None):
        if image is not None:
            raise GlimmerError("the Glimmer backend is text-only here; use Spark for image questions")
        options = {"temperature": 0}   # a plan is compiled, not written: same narration, same plan
        if self.gpu_layers is not None:
            options["num_gpu"] = self.gpu_layers   # layers on the GPU; the rest run on the CPU (docs/GLIMMER.md)
        body = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if self.think is not None:
            body["think"] = self.think   # a request field, not an entry of options
        if json_schema is not None:
            body["format"] = json_schema["schema"]
        post = self.post or requests.post
        started = perf_counter()
        try:
            r = post(self.url, json=body, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise GlimmerError(f"no Ollama at {self.url}: start it with `ollama serve`") from e
        except requests.Timeout as e:
            raise GlimmerError(f"Ollama took over {self.timeout} s") from e
        if r.status_code != 200:
            raise GlimmerError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        out = r.json()
        text = out.get("message", {}).get("content", "")
        data = None
        if json_schema is not None:
            try:
                data = json.loads(text)
            except ValueError:
                data = None   # compile_plan re-parses the text and raises CompileError with it
        ns = out.get("eval_duration") or 0
        return Reply(text, data, perf_counter() - started, out.get("eval_count", 0) / (ns / 1e9) if ns else 0.0)


def make_ask(**kw):
    return OllamaAsk(**kw)


def compiler_ask():
    """The ask compile_plan uses when none is passed: ASSEMVIO_COMPILER=glimmer|spark (default spark)."""
    choice = config_env.get(COMPILER_ENV, "spark").strip().lower()
    if choice == "glimmer":
        return OllamaAsk()
    if choice == "spark":
        from .spark import ask
        return ask
    raise ValueError(f"{COMPILER_ENV}={choice!r}: use glimmer or spark")
