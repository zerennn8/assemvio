"""Build plan: validated, executable steps. Model output must pass through here before it can drive anything."""
import json
from dataclasses import dataclass

VERIFICATIONS = {"visual", "human"}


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
        steps, used = [], set()
        try:
            for s in d["steps"]:
                if s["verification"] not in VERIFICATIONS:
                    raise PlanError(f"step {s['id']}: verification must be one of {sorted(VERIFICATIONS)}")
                place = {}
                for p in s["place"]:
                    slot = p["slot"]
                    if slot not in board.slots:
                        raise PlanError(f"step {s['id']}: unknown slot {slot!r}")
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
