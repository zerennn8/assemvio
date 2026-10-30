"""ANSWER mode: the worker types a question; Muse Spark explains what the camera and the verifier found.

The verifier decides; Spark only explains (CLAUDE.md: code decides, models judge and explain). Spark gets
the warped board crop, the plan step, what should be on the board after it (expected map), what both
witnesses saw, and the verdict. Its reply goes through guard() (builder, Oct 29): every terminal the block
has (config/terminal_block.json) may be named, but a sentence that pairs a part with a terminal must match
the JSON, and a sentence with an unknown terminal or part is dropped whole. A sentence saying a step is
done/passed/correct/complete/good to go is dropped unless that step's verdict is PASS. Two sentences at most; nothing
left means "not sure". Any failure (no budget, HTTP error) answers "not sure".
"""
import json
import logging
import re

log = logging.getLogger("assemvio.answer")

NOT_SURE = "not sure"
# Builder, Oct 29: the JSON (what the code saw and decided) wins for terminals and the verdict; the image is
# for appearance and identity. The old last rule ("if the JSON doesn't answer, say not sure") made every
# image-only question, like the block's colour, come back "not sure".
SYSTEM = (
    "You help a new worker wire a terminal block. Answer only the question asked, in one or two sentences. "
    "Name terminals as 'terminal N'. Use the JSON for what is in each terminal and for the verdict; the JSON always wins. "
    "Use the image for appearance and identity (colours, shapes, what an object is). If neither answers, "
    "say: not sure. The verdict was decided by the checking code: explain it, never overrule it or say a "
    "step is done when the verdict says otherwise."
)
PART_WORDS = r"(?:(?:red|blue|black|green|yellow|white|orange|brown|grey|gray) wire|diode|resistor|LED|capacitor|battery holder)"
TERMINAL_RE = re.compile(r"\b(?:terminal|slot|hole)s?\s+(\d+)\b|\bT(\d+)\b", re.IGNORECASE)
PART_RE = re.compile(rf"\b{PART_WORDS}s?\b", re.IGNORECASE)
# A claim that a step is finished. Only the verdict may say that: such a sentence survives only when the step it
# is about passed (P2-2). A "not"/"n't"/"never"/"no" before the word makes it the opposite claim, which stays.
DONE_RE = re.compile(r"\b(?:done|pass(?:ed|es)?|correct|complete[ds]?|finished|good to go)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(?:not|never|no)\b|n't\b", re.IGNORECASE)
STEP_RE = re.compile(r"\bsteps?\s+(\d+)\b", re.IGNORECASE)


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


def _pairs(context):
    """{(slot, part)} the JSON supports: observed by either witness, expected, placed by the step, or named in
    a verdict error. A sentence's contents claims must come from here."""
    pairs = set(context["step"]["place"].items()) | set(context["expected_after_step"].items())
    for side in (context["observed"] or {}).values():
        pairs |= set(side.items())
    for e in (context["verdict"] or {}).get("errors", []):
        pairs |= {(e["slot"], p) for p in (e.get("expected"), e.get("observed")) if isinstance(p, str)}
    return {(s.upper(), p.lower()) for s, p in pairs}


def _block_terminals():
    from .block import Block
    return {f"T{i}" for i in range(1, Block.load().holes + 1)}


def _keep(sentence, nameable, pairs, parts):
    terminals = {f"T{a or b}".upper() for a, b in TERMINAL_RE.findall(sentence)}
    named = {m.group(0).lower().rstrip("s") for m in PART_RE.finditer(sentence)}
    if terminals - nameable or named - parts:
        return False          # a terminal the block doesn't have, or a part nobody saw or planned
    if terminals and named:   # a contents claim: each part must sit in one of this sentence's terminals
        return all(any((t, p) in pairs for t in terminals) for p in named)
    return True


def _claims_done_wrongly(sentence, context):
    """True if the sentence says a step is done while the verdict doesn't back it: the current step (named or
    not) needs a PASS; an earlier step already passed; a later step was never checked. A context with no step
    id (shift_report's whole-shift counts) has no step verdict to check against, so this never fires there."""
    current = context["step"].get("id")
    if current is None:
        return False
    for m in DONE_RE.finditer(sentence):
        if NEGATION_RE.search(sentence[:m.start()]):
            continue
        ids = {int(i) for i in STEP_RE.findall(sentence)}
        if any(i > current for i in ids):
            return True
        if (not ids or current in ids) and (context["verdict"] or {}).get("state") != "PASS":
            return True
    return False


def guard(text, context, nameable=None):
    """At most 2 of text's sentences that hold up against the context; "not sure" if none do.
    nameable: terminals that may always be named (default T1..Tn from config/terminal_block.json)."""
    pairs = _pairs(context)
    parts = {p for _, p in pairs}
    nameable = (nameable or _block_terminals()) | {s for s, _ in pairs} | {
        s.upper() for s in (context["verdict"] or {}).get("missing", [])}
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    kept = [s for s in sentences if _keep(s, nameable, pairs, parts) and not _claims_done_wrongly(s, context)]
    return " ".join(kept[:2]) or NOT_SURE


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
