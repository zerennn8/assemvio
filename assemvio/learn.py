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
