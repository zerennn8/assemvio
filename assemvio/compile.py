r"""Plan from geometry: the expert's recording, cut at each spoken "next", becomes plan JSON.

place_k = O_k \ O_(k-1): every (slot, part) seen at mark k that wasn't there at mark k-1.
Code decides *what* each step places; the language model only writes the words (instructions stay "" here).
A step where nothing visible changed (tighten, check, seat) becomes verification "human":
the camera can't judge it, so the worker confirms. So does a step whose part has a polarity mark the
expert's recording didn't show: the plan can't say which way round, so the step is "human" and the
output's "warnings" says why, instead of silently dropping polarity.
The output is untrusted like any model output: it must pass Plan.from_dict before it drives anything.
"""
from .observe import POLARITY_MARKS, is_wire


def _pairs(obs):
    return {(slot, seen.part) for slot, seen in obs.occupied.items()}


def _placement(obs, slot, part):
    """Rigid parts keep the expert's measured axis; wires don't, because routing bends them and the
    angle would flag correct builds. The axis is undirected (mod 180), so polarity comes from the
    part's mark instead (direction_deg, mod 360), when one was seen."""
    p = {"slot": slot, "part": part}
    if not is_wire(part):
        seen = obs.occupied[slot]
        p["orientation_deg"] = round(seen.theta_deg)
        if seen.direction_deg is not None:
            p["polarity_deg"] = round(seen.direction_deg) % 360
    return p


def compile_plan(observations, baseline=None):
    """observations[k]: the Observation at the (k+1)-th "next" mark. baseline: the board before step 1
    (None = empty)."""
    prev = _pairs(baseline) if baseline is not None else set()
    steps, warnings = [], []
    for i, obs in enumerate(observations, start=1):
        now = _pairs(obs)
        place = [_placement(obs, s, p) for s, p in sorted(now - prev)]
        unseen = [p for p in place if p["part"] in POLARITY_MARKS and "polarity_deg" not in p]
        for p in unseen:
            warnings.append({"step": i, "slot": p["slot"], "part": p["part"], "kind": "polarity_mark_not_seen",
                             "message": f"{POLARITY_MARKS[p['part']]} not seen in {p['slot']}; "
                                        "worker must confirm polarity"})
        steps.append({"id": i, "instruction": "", "place": place,
                      "verification": "visual" if place and not unseen else "human"})
        prev = now
    return {"steps": steps, "warnings": warnings}
