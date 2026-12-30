"""Build plan: validated, executable steps. Model output must pass through here before it can drive anything."""
import json
import math
from dataclasses import dataclass

from . import hardware

VERIFICATIONS = {"visual", "human"}
# Wire colours a plan may name. Black and green are on the workpiece but this rig can't verify them (black
# shroud reads as shadow, green sits on the green block), so they get their own error; other colours are refused.
ALLOWED_COLOURS = ("red", "blue", "yellow")
UNVERIFIABLE_COLOURS = ("black", "green")
COLOUR_WORDS = ALLOWED_COLOURS + UNVERIFIABLE_COLOURS + ("white", "orange", "brown", "grey", "gray", "purple", "violet", "pink", "cyan")

def allowed_colours():
    """ALLOWED_COLOURS, plus any the connector's fitted wire model (hardware.wire_model_json) has learned."""
    path = hardware.wire_model_json()
    if path is None:
        return ALLOWED_COLOURS
    looks = json.loads(path.read_text())["looks"].values()
    learned = set.intersection(*({c.split()[0] for c in look["classes"] if c.endswith(" wire")} for look in looks))
    return ALLOWED_COLOURS + tuple(sorted(learned - set(ALLOWED_COLOURS)))


ANGLES = ("orientation_deg", "polarity_deg")


def validate_plan(plan, terminals=None):
    """Every reason plan (a plan dict, as loaded or as a model returned it) can't drive a build: a list of
    strings, empty if none. Never raises: anything malformed is an error in the list, not an exception.
    terminals: allowed slot ids (default hardware.TERMINALS)."""
    allowed = allowed_colours()
    terminals = set(terminals if terminals is not None else hardware.TERMINALS)
    errors = []
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list) or not plan["steps"]:
        return ["plan needs a non-empty 'steps' list"]
    seen_ids = set()
    for i, s in enumerate(plan["steps"], 1):
        if not isinstance(s, dict):
            errors.append(f"step {i}: not an object")
            continue
        sid = s.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            errors.append(f"step {i}: 'id' must be an integer, got {sid!r}")
        elif sid in seen_ids:
            errors.append(f"step {i}: duplicate step id {sid}")
        else:
            seen_ids.add(sid)
        if not isinstance(s.get("instruction", ""), str):
            errors.append(f"step {i}: 'instruction' must be a string")
        if s.get("verification") not in VERIFICATIONS:
            errors.append(f"step {i}: 'verification' must be one of {sorted(VERIFICATIONS)}")
        place = s.get("place")
        if not isinstance(place, list):
            errors.append(f"step {i}: 'place' must be a list")
            continue
        for j, p in enumerate(place, 1):
            where = f"step {i} placement {j}"
            if not isinstance(p, dict):
                errors.append(f"{where}: not an object")
                continue
            slot, part = p.get("slot"), p.get("part")
            if not isinstance(slot, str):
                errors.append(f"{where}: 'slot' must be a string")
            elif slot not in terminals:
                errors.append(f"{where}: terminal {slot!r} is not one of {sorted(terminals, key=lambda t: (len(t), t))}")
            if not isinstance(part, str):
                errors.append(f"{where}: 'part' must be a string")
            elif not part.strip():
                errors.append(f"{where}: empty part name")
            else:
                words = part.lower().split()
                bad = [w for w in words if w in COLOUR_WORDS and w not in allowed]
                unverifiable = [w for w in bad if w in UNVERIFIABLE_COLOURS]
                if unverifiable:
                    errors.append(f"{where}: Colour {unverifiable[0]} can't be verified on this rig.")
                elif bad:
                    errors.append(f"{where}: colour {bad[0]!r} is not one of {list(allowed)}")
                elif "wire" in words and not any(w in allowed for w in words):
                    errors.append(f"{where}: a wire needs a colour from {list(allowed)}")
            for k in ANGLES:
                v = p.get(k)
                if v is None:
                    continue
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    errors.append(f"{where}: {k!r} must be a number, got {v!r}")
                elif not math.isfinite(v):
                    errors.append(f"{where}: {k!r} must be finite, got {v!r}")
    return errors


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Placement:
    part: str
    orientation_deg: float | None = None   # undirected long axis, compared mod 180
    polarity_deg: float | None = None      # body -> polarity mark, compared mod 360


@dataclass
class Step:
    id: int
    instruction: str
    place: dict           # slot -> Placement
    verification: str     # "visual" (camera decides) or "human" (worker confirms)


class Plan:
    def __init__(self, steps):
        self.steps = steps

    @classmethod
    def from_dict(cls, d, board):
        errors = validate_plan(d)
        if errors:
            raise PlanError("; ".join(errors))
        steps, used = [], set()
        try:
            for s in d["steps"]:
                if s["verification"] not in VERIFICATIONS:
                    raise PlanError(f"step {s['id']}: verification must be one of {sorted(VERIFICATIONS)}")
                place = {}
                for p in s["place"]:
                    slot = p["slot"]
                    # Slot ids were checked against hardware.TERMINALS by validate_plan: one schema, not board.slots.
                    if slot in used:
                        raise PlanError(f"step {s['id']}: slot {slot!r} is already filled by an earlier step")
                    used.add(slot)
                    place[slot] = Placement(p["part"], p.get("orientation_deg"), p.get("polarity_deg"))
                steps.append(Step(s["id"], s.get("instruction", ""), place, s["verification"]))
        except (KeyError, TypeError) as e:
            raise PlanError(f"malformed plan: {e!r}") from e
        if not steps:
            raise PlanError("plan has no steps")
        return cls(steps)

    @classmethod
    def load(cls, path, board):
        with open(path) as f:
            return cls.from_dict(json.load(f), board)

    def expected_after(self, k):
        """E_k: every (slot -> part) that should be on the board once step k is done."""
        expected = {}
        for s in self.steps[:k + 1]:
            expected.update(s.place)
        return expected
