"""Expert narration -> plan JSON in plan_example.json's format, schema-checked, then Plan.from_dict-checked.

    compile_plan(narration, board, ask=local_llm.ask) -> {"steps": [...]}

The model only turns words into the plan structure; code then checks it (check_schema: types, required keys,
verification values) and validates it against the board (Plan.from_dict: known slots, no slot filled twice),
and writes it in canonical form (key order, ids 1..n). Nothing the model returns drives anything until it
has passed both. A wire step the model marked "human" is turned back into one the camera checks
(place_wire_steps). `ask` is any callable with local_llm.ask's signature (messages, image=None, json_schema=None)
returning an object with .data (parsed JSON) or .text, so another model can stand in here.

Not the same as compile.compile_plan, which builds a plan from the geometry seen at each "next" mark; the two
meet later (narration words + geometry placements).
"""
import json
import re

from . import hardware
from .plan import COLOUR_WORDS, VERIFICATIONS, Plan, PlanError, validate_plan

SYSTEM = (
    "You turn an expert's spoken narration of a wiring job into build steps. One step per part placed, in "
    "the order spoken. slot: the board slot id for 'terminal N' is 'TN'. part: '<colour> wire' for wires "
    "(e.g. 'blue into terminal 3' is a 'blue wire'). instruction: '<Part> into terminal N.' with the part "
    "capitalized, e.g. 'Red wire into terminal 2.'. verification: 'visual' for every wire that goes into a "
    "terminal, with that wire in place; 'human' with an empty place list only for actions that place nothing "
    "(tighten, crimp, test). Don't add steps the narration doesn't say. why: one short sentence, from the narration, on why the step matters (empty if "
    "the narration gives no reason). Example: 'yellow in 5, that's the signal, then tighten it' is "
    '{"steps": [{"id": 1, "verification": "visual", "place": [{"slot": "T5", "part": "yellow wire"}], '
    '"instruction": "Yellow wire into terminal 5.", "why": "It is the signal."}, {"id": 2, "verification": '
    '"human", "place": [], "instruction": "Tighten the screw.", "why": ""}]}'
)
PLACE_SCHEMA = {"type": "object", "properties": {"slot": {"type": "string"}, "part": {"type": "string"}},
                "required": ["slot", "part"]}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {
        "type": "object",
        # Who checks and what is placed come before the wording, so the model settles them first.
        "properties": {"id": {"type": "integer"},
                       "verification": {"type": "string", "enum": sorted(VERIFICATIONS, reverse=True)},
                       "place": {"type": "array", "items": PLACE_SCHEMA},
                       "instruction": {"type": "string"}, "why": {"type": "string"}},
        "required": ["id", "instruction", "place", "verification"]}}},
    "required": ["steps"],
}
OPTIONAL_ANGLES = ("orientation_deg", "polarity_deg")   # allowed in plan files; geometry fills them, not words

# An instruction that is nothing but one wire going into one terminal: "Red wire into terminal 2.", "Put the red
# wire into T2". The whole text has to match, so "Tighten the red wire in terminal 2" is not one.
WIRE_STEP = re.compile(
    r"(?:(?:put|place|insert|push|plug|connect)\s+)?(?:the\s+)?"
    rf"(?P<colour>{'|'.join(COLOUR_WORDS)})(?:\s+wire)?(?:\s+goes)?\s+(?:into|in|to)\s+"
    r"(?:terminal\s+|T)(?P<n>\d+)\s*\.?", re.IGNORECASE)


class CompileError(ValueError):
    pass


def check_schema(d):
    """Raise CompileError unless d has PLAN_SCHEMA's shape (plus optional numeric angles on placements)."""
    def need(cond, what):
        if not cond:
            raise CompileError(f"plan JSON: {what}")
    need(isinstance(d, dict) and isinstance(d.get("steps"), list) and d["steps"], "needs a non-empty 'steps' list")
    for i, s in enumerate(d["steps"], 1):
        need(isinstance(s, dict), f"step {i} is not an object")
        need(isinstance(s.get("id"), int) and not isinstance(s.get("id"), bool), f"step {i}: 'id' must be an integer")
        need(isinstance(s.get("instruction"), str), f"step {i}: 'instruction' must be a string")
        need(s.get("verification") in VERIFICATIONS, f"step {i}: 'verification' must be one of {sorted(VERIFICATIONS)}")
        need(isinstance(s.get("place"), list), f"step {i}: 'place' must be a list")
        for p in s["place"]:
            need(isinstance(p, dict) and isinstance(p.get("slot"), str) and isinstance(p.get("part"), str),
                 f"step {i}: each placement needs string 'slot' and 'part'")
            for k in OPTIONAL_ANGLES:
                need(p.get(k) is None or isinstance(p[k], (int, float)), f"step {i}: '{k}' must be a number")


def place_wire_steps(d):
    """Who checks a step is decided here, not by the model. A step whose instruction is one wire into one terminal
    but which places nothing gets that placement; every step that places something is checked by the camera. Left
    alone, the worker's word would pass a wire nobody looked at. A "visual" step that places nothing is refused:
    there is nothing to look for."""
    steps = []
    for i, s in enumerate(d["steps"], 1):
        place = s["place"]
        if not place and (m := WIRE_STEP.fullmatch(s["instruction"].strip())):
            place = [{"slot": f"T{int(m['n'])}", "part": f"{m['colour'].lower()} wire"}]
        if not place and s["verification"] == "visual":
            raise CompileError(f"step {i}: 'visual' but it places nothing: {s['instruction']!r}")
        steps.append({**s, "place": place, "verification": "visual" if place else "human"})
    return {**d, "steps": steps}


def _canonical(d):
    steps = []
    for i, s in enumerate(d["steps"], 1):
        place = []
        for p in s["place"]:
            q = {"slot": p["slot"], "part": p["part"]}
            q.update({k: p[k] for k in OPTIONAL_ANGLES if p.get(k) is not None})
            place.append(q)
        step = {"id": i, "instruction": s["instruction"], "place": place, "verification": s["verification"]}
        if isinstance(s.get("why"), str) and s["why"].strip():   # optional: learn mode keeps it, Plan ignores it
            step["why"] = s["why"].strip()
        steps.append(step)
    return {"steps": steps}


def compile_plan(narration, board, ask=None):
    """Plan dict for the narration, or CompileError / PlanError if the model's answer doesn't hold up."""
    if ask is None:
        from .local_llm import ask
    slots = ", ".join(sorted(hardware.TERMINALS, key=lambda s: (len(s), s)))
    user = f"Board slots: {slots}.\nNarration: {narration}"
    reply = ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                json_schema={"name": "Plan", "schema": PLAN_SCHEMA})
    data = reply.data
    if data is None:
        try:
            data = json.loads(reply.text)
        except ValueError as e:
            raise CompileError(f"reply is not JSON: {reply.text[:200]!r}") from e
    check_schema(data)
    data = place_wire_steps(data)
    errors = validate_plan(data)   # before _canonical, which would renumber duplicate ids away
    if errors:
        raise PlanError("; ".join(errors))
    plan = _canonical(data)
    Plan.from_dict(plan, board)   # unknown slot, slot filled twice, ... -> PlanError
    return plan
