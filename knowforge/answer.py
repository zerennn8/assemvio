"""ANSWER mode: the worker types a question; Muse Spark explains what the camera and the verifier found.

The verifier decides; Spark only explains (CLAUDE.md: code decides, models judge and explain). Spark gets
the warped board crop, the plan step, what should be on the board after it (expected map), what both
witnesses saw, and the verdict. Its reply goes through guard(): any terminal or part that isn't in that
context becomes "not sure", and the reply is cut to two sentences, so a confident invention can't reach
the worker's ear. Any failure (no budget, HTTP error) answers "not sure".
"""
import json
import logging
import re

log = logging.getLogger("knowforge.answer")

NOT_SURE = "not sure"
# Builder, Oct 29: the JSON (what the code saw and decided) wins for terminals and the verdict; the image is
# for appearance and identity. The old last rule ("if the JSON doesn't answer, say not sure") made every
# image-only question, like the block's colour, come back "not sure".
SYSTEM = (
    "You help a new worker wire a terminal block. Answer in at most 2 sentences; name terminals as "
    "'terminal N'. Use the JSON for what is in each terminal and for the verdict; the JSON always wins. "
    "Use the image for appearance and identity (colours, shapes, what an object is). If neither answers, "
    "say: not sure. The verdict was decided by the checking code: explain it, never overrule it or say a "
    "step is done when the verdict says otherwise."
)
PART_WORDS = r"(?:(?:red|blue|black|green|yellow|white|orange|brown|grey|gray) wire|diode|resistor|LED|capacitor|battery holder)"
TERMINAL_RE = re.compile(r"\b(?:terminal|slot|hole)s?\s+(\d+)\b|\bT(\d+)\b", re.IGNORECASE)
PART_RE = re.compile(rf"\b{PART_WORDS}s?\b", re.IGNORECASE)


def build_context(step, expected, look, verdict):
    """What Spark may talk about, as plain JSON. expected: {slot: part} after this step."""
    seen = lambda o: {s: x.part for s, x in sorted(o.occupied.items())}
    return {
        "step": {"id": step.id, "instruction": step.instruction, "place": {s: p.part for s, p in step.place.items()}},
        "expected_after_step": dict(expected),
        "observed": None if look is None else {"camera": seen(look.sam), "colour_check": seen(look.colour)},
        "verdict": None if verdict is None else {"state": verdict.state, "reason": verdict.reason,
                                                 "errors": verdict.errors, "missing": verdict.missing},
    }


def _known(context):
    slots, parts = set(), set()
    slots |= set(context["step"]["place"]); parts |= set(context["step"]["place"].values())
    slots |= set(context["expected_after_step"]); parts |= set(context["expected_after_step"].values())
    for side in (context["observed"] or {}).values():
        slots |= set(side); parts |= set(side.values())
    v = context["verdict"] or {}
    for e in v.get("errors", []):
        slots.add(e["slot"])
        parts |= {p for p in (e.get("expected"), e.get("observed")) if isinstance(p, str)}
    slots |= set(v.get("missing", []))
    return {s.upper() for s in slots}, {p.lower() for p in parts}


def guard(text, context):
    """text with unknown terminals/parts replaced by "not sure", cut to 2 sentences."""
    slots, parts = _known(context)

    def terminal(m):
        return m.group(0) if f"T{m.group(1) or m.group(2)}" in slots else NOT_SURE

    def part(m):
        word = m.group(0).lower()
        return m.group(0) if word in parts or word.rstrip("s") in parts else NOT_SURE

    text = PART_RE.sub(part, TERMINAL_RE.sub(terminal, text.strip()))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    return " ".join(sentences[:2]) or NOT_SURE


def messages_for(question, context):
    """The chat messages for one question: the rules, then the question and the context JSON."""
    user = (f"Question: {' '.join(question.split())}\n"
            f"What the camera and plan say (JSON):\n{json.dumps(context)}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def answer(question, context, crop=None, ask=None):
    """Spark's guarded answer to one typed question. ask: spark.ask (or a fake / local model)."""
    if ask is None:
        from .spark import ask
    try:
        reply = ask(messages_for(question, context), image=crop)
    except Exception as e:   # budget, HTTP, parse: the worker hears "not sure", the log says why
        log.info("answer failed: %s: %s", type(e).__name__, e)
        return NOT_SURE
    guarded = guard(reply.text, context)
    if guarded != reply.text.strip():
        log.info("answer guarded: %r -> %r", reply.text, guarded)
    return guarded
