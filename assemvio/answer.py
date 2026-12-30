"""ANSWER mode: the worker types a question; the language model explains what the camera and the verifier found.

The verifier decides; the model only explains (CLAUDE.md: code decides, models judge and explain). The model gets
the warped board crop, the plan step, what should be on the board after it (expected map), what both
witnesses saw, and the verdict; "expected" (the plan) and "observed" (the cross-check) are separate keys,
never merged. The model's words are only an answer: the status line, the step's completion and what a terminal
holds are said and shown from templates over the verdict (mentor.say_instruction). Its reply goes through guard() (builder, Oct 29): every terminal the block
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
PART_WORDS = r"(?:(?:red|blue|black|green|yellow|white|orange|brown|grey|gray|purple|violet|pink) wire|diode|resistor|LED|capacitor|battery holder)"
# A sentence saying what a terminal holds NOW: it must match what was seen, never only the plan (P2-3).
OCCUPANCY_RE = re.compile(r"\b(?:has|have|holds?|holding|contains?|containing|is in|are in|sits?|sitting|"
                          r"there is|there's|see|sees|seen|saw|plugged|inserted|occupied)\b", re.IGNORECASE)
TERMINAL_RE = re.compile(r"\b(?:terminal|slot|hole)s?\s+(\d+)\b|\bT(\d+)\b", re.IGNORECASE)
PART_RE = re.compile(rf"\b{PART_WORDS}s?\b", re.IGNORECASE)
# A claim that a step is finished. Only the verdict may say that: such a sentence survives only when the step it
# is about passed (P2-2). A "not"/"n't"/"never"/"no" before the word makes it the opposite claim, which stays.
# "Is it right?" answered with "Yes." is the same claim ("right" as a direction is not).
DONE_RE = re.compile(
    r"\b(?:done|pass(?:ed|es)?|correct|complete[ds]?|finished|good|fine|ok|okay|all set"
    r"|(?<!the )right(?!\s+(?:side|hand|end|edge|of|now)\b)|the right (?:wire|one|place|colou?r|terminal|hole)"
    r"|nothing (?:is |looks )?wrong|no (?:mistakes?|problems?|errors?))\b"
    r"|^\W*(?:yes|yep|yeah)(?:\W+(?:it|that|this|they)\W+(?:is|are|does|do|looks?))?\W*$", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(?:not|never|no)\b|n't\b", re.IGNORECASE)
STEP_RE = re.compile(r"\bsteps?\s+(\d+)\b", re.IGNORECASE)


def build_context(step, expected, look, verdict):
    """What the model may talk about, as plain JSON. expected: {slot: part} after this step."""
    seen = lambda o: {s: x.part for s, x in sorted(o.occupied.items())}
    return {
        "step": {"id": step.id, "instruction": step.instruction, "place": {s: p.part for s, p in step.place.items()}},
        "expected": dict(expected),   # the plan: what should be on the board after this step
        # what the two witnesses saw (the cross-check), kept apart from the plan: never merged with "expected"
        "observed": None if look is None else {"camera": seen(look.shape), "colour_check": seen(look.colour)},
        "verdict": None if verdict is None else {"state": verdict.state, "reason": verdict.reason,
                                                 "errors": verdict.errors, "missing": verdict.missing},
    }


def _pairs(context):
    """({(slot, part)} seen, {(slot, part)} planned) that the JSON supports, kept apart (P2-3). Seen: either
    witness, or the observed side of a verdict error. Planned: the step's placements, "expected", or the
    expected side of a verdict error."""
    seen, planned = set(), set(context["step"]["place"].items()) | set(context["expected"].items())
    for side in (context["observed"] or {}).values():
        seen |= set(side.items())
    for e in (context["verdict"] or {}).get("errors", []):
        seen |= {(e["slot"], e["observed"])} if isinstance(e.get("observed"), str) else set()
        planned |= {(e["slot"], e["expected"])} if isinstance(e.get("expected"), str) else set()
    norm = lambda ps: {(s.upper(), p.lower()) for s, p in ps}
    return norm(seen), norm(planned)


def _block_terminals():
    from . import hardware
    return set(hardware.TERMINALS)


def _keep(sentence, nameable, seen, planned, parts):
    terminals = {f"T{a or b}".upper() for a, b in TERMINAL_RE.findall(sentence)}
    named = {m.group(0).lower().rstrip("s") for m in PART_RE.finditer(sentence)}
    if terminals - nameable or named - parts:
        return False          # a terminal the block doesn't have, or a part nobody saw or planned
    if terminals and named:   # a contents claim: each part must sit in one of this sentence's terminals
        fits = lambda pairs: all(any((t, p) in pairs for t in terminals) for p in named)
        # what a terminal holds comes from the witnesses; plan talk ("needs", "goes in") from the plan
        return fits(seen) or (not OCCUPANCY_RE.search(sentence) and fits(planned))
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
    nameable: terminals that may always be named (default hardware.TERMINALS)."""
    seen, planned = _pairs(context)
    pairs = seen | planned
    parts = {p for _, p in pairs}
    nameable = (nameable or _block_terminals()) | {s for s, _ in pairs} | {
        s.upper() for s in (context["verdict"] or {}).get("missing", [])}
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    kept = [s for s in sentences if _keep(s, nameable, seen, planned, parts) and not _claims_done_wrongly(s, context)]
    return " ".join(kept[:2]) or NOT_SURE


def messages_for(question, context):
    """The chat messages for one question: the rules, then the question and the context JSON."""
    user = (f"Question: {' '.join(question.split())}\n"
            f"What the camera and plan say (JSON):\n{json.dumps(context)}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def answer(question, context, crop=None, ask=None):
    """The model's guarded answer to one typed question. ask: local_llm.ask (or a fake / local model)."""
    if ask is None:
        from .local_llm import ask
    try:
        reply = ask(messages_for(question, context), image=crop)
    except Exception as e:   # budget, HTTP, parse: the worker hears "not sure", the log says why
        log.info("answer failed: %s: %s", type(e).__name__, e)
        return NOT_SURE
    guarded = guard(reply.text, context)
    if guarded != reply.text.strip():
        log.info("answer guarded: %r -> %r", reply.text, guarded)
    return guarded
