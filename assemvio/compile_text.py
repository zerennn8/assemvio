"""Expert narration -> plan JSON in plan_example.json's format, schema-checked, then Plan.from_dict-checked.

    compile_plan(narration, board, ask=spark.ask) -> {"steps": [...]}

The model only turns words into the plan structure; code then checks it (check_schema: types, required keys,
verification values) and validates it against the board (Plan.from_dict: known slots, no slot filled twice),
and writes it in canonical form (key order, ids 1..n). Nothing the model returns drives anything until it
has passed both. `ask` is any callable with spark.ask's signature (messages, image=None, json_schema=None)
returning an object with .data (parsed JSON) or .text, so a local Muse Glimmer can replace Spark here.

Not the same as compile.compile_plan, which builds a plan from the geometry seen at each "next" mark; the two
meet later (narration words + geometry placements).
"""
import json

from . import hardware
from .plan import VERIFICATIONS, Plan, PlanError, validate_plan

SYSTEM = (
    "You turn an expert's spoken narration of a wiring job into build steps. One step per part placed, in "
    "the order spoken. slot: the board slot id for 'terminal N' is 'TN'. part: '<colour> wire' for wires "
    "(e.g. 'blue into terminal 3' is a 'blue wire'). instruction: '<Part> into terminal N.' with the part "
    "capitalized, e.g. 'Red wire into terminal 2.'. verification: 'visual' for placements the camera can "
    "see; 'human' with an empty place list for actions it can't (tighten, crimp, test). Don't add steps the "
    "narration doesn't say. why: one short sentence, from the narration, on why the step matters (empty if "
    "the narration gives no reason)."
)
PLACE_SCHEMA = {"type": "object", "properties": {"slot": {"type": "string"}, "part": {"type": "string"}},
                "required": ["slot", "part"]}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "instruction": {"type": "string"}, "why": {"type": "string"},
                       "place": {"type": "array", "items": PLACE_SCHEMA},
                       "verification": {"type": "string", "enum": sorted(VERIFICATIONS)}},
        "required": ["id", "instruction", "place", "verification"]}}},
    "required": ["steps"],
}
OPTIONAL_ANGLES = ("orientation_deg", "polarity_deg")   # allowed in plan files; geometry fills them, not words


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
        from .glimmer import compiler_ask
        ask = compiler_ask()   # ASSEMVIO_COMPILER=glimmer|spark, default spark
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
    errors = validate_plan(data)   # before _canonical, which would renumber duplicate ids away
    if errors:
        raise PlanError("; ".join(errors))
    plan = _canonical(data)
    Plan.from_dict(plan, board)   # unknown slot, slot filled twice, ... -> PlanError
    return plan
