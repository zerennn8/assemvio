"""Learn mode (key L in mentor_demo): the expert builds once, presses L, types what they did, and Assemvio
writes config/plan_learned.json.

One look decides WHAT is WHERE: SAM with one prompt per allowed wire colour (at most 3 paid calls) and the
colour witness on the same frame, compared as crosscheck does. The narration decides only the ORDER and one
"why" per step (compile_plan: Spark or Glimmer, one call). Code merges the two; where they contradict, the
camera wins and says so. Any terminal the look is unsure of stops the learn: nothing is saved.
"""
from . import hardware
from .crosscheck import _colour_of, disagreements, merged
from .plan import ALLOWED_COLOURS

LEARN_PROMPTS = tuple(f"{c} wire" for c in ALLOWED_COLOURS)[:3]   # one paid SAM call each


def _order(slot):
    return (len(slot), slot)


def _number(slot):
    return slot[1:] if slot[:1] == "T" and slot[1:].isdigit() else slot


def observed_map(look):
    """({slot: part}, unsure slots in terminal order) from one crosscheck.Look. There is no second look in
    learn mode, so anything a recheck would settle in novice mode (a SAM/colour split) is UNSURE here, as are
    a low SAM score, an occluded slot, and a wire neither witness can name a colour for."""
    obs = merged(look.sam, look.colour)
    unsure = set(obs.occluded)
    unsure |= {s for s in obs.occupied if look.sam.scores.get(s, 1.0) < hardware.SAM_MIN_SCORE}
    unsure |= set(disagreements(obs, look.colour))
    unsure |= {s for s, seen in obs.occupied.items() if _colour_of(seen.part) is None}
    observed = {s: seen.part for s, seen in sorted(obs.occupied.items(), key=lambda kv: _order(kv[0]))
                if s not in unsure}
    return observed, sorted(unsure, key=_order)


def unsure_message(unsure):
    return f"Not sure about terminal {_number(unsure[0])}. Fix it and press L again."


def _instruction(slot, part):
    return f"{part[:1].upper()}{part[1:]} into terminal {_number(slot)}."


def merge(observed, compiled):
    """(plan dict, warnings). Terminals and colours come from observed; step order, human steps and each step's
    "why" from compiled (compile_plan's answer to the narration). Instructions are rewritten from what was seen,
    since the model's words may name the wrong terminal. Rules, all in code:
      - a narrated placement that matches observed exactly keeps its terminal (claimed before anything else);
      - else the same part at another unclaimed terminal (first in terminal order): "You said T4, I saw T3.";
      - else something else at the narrated terminal: the seen part, with a warning;
      - else nothing seen for it: left out, with a warning;
      - observed wires the narration never placed: appended in terminal order."""
    steps, warnings = [], []
    used = {p["slot"] for s in compiled["steps"] for p in s["place"] if observed.get(p["slot"]) == p["part"]}
    for s in compiled["steps"]:
        why = s.get("why", "")
        if not s["place"]:   # a human step (tighten, test): the camera has nothing to say about it
            steps.append({"instruction": s["instruction"], "place": [], "verification": s["verification"], "why": why})
            continue
        slots = []
        for p in s["place"]:
            slot, part = p["slot"], p["part"]
            if observed.get(slot) == part:
                slots.append(slot)
                continue
            alt = next((t for t in sorted(observed, key=_order) if t not in used and observed[t] == part), None)
            if alt is not None:
                warnings.append(f"You said {slot}, I saw {alt}. Using {alt}.")
            elif slot in observed and slot not in used:
                alt = slot
                warnings.append(f"You said {part} in {slot}, I saw {observed[slot]}. Using {observed[slot]}.")
            else:
                warnings.append(f"You said {part} in {slot}, I didn't see it. Leaving it out.")
                continue
            used.add(alt)
            slots.append(alt)
        if slots:
            steps.append({"instruction": " ".join(_instruction(t, observed[t]) for t in slots),
                          "place": [{"slot": t, "part": observed[t]} for t in slots],
                          "verification": "visual", "why": why})
    for t in sorted(observed, key=_order):
        if t not in used:
            steps.append({"instruction": _instruction(t, observed[t]), "place": [{"slot": t, "part": observed[t]}],
                          "verification": "visual", "why": ""})
            warnings.append(f"You didn't mention the {observed[t]} in {t}. Added it as step {len(steps)}.")
    return {"steps": [{"id": i, **s} for i, s in enumerate(steps, 1)]}, warnings
