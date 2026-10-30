"""Learn mode (key L in mentor_demo): the expert builds once, presses L, types what they did, and Assemvio
writes config/plan_learned.json.

One look decides WHAT is WHERE: SAM with one prompt per allowed wire colour (at most 3 paid calls) and the
colour witness on the same frame, compared as crosscheck does. The narration decides only the ORDER and one
"why" per step (compile_plan: Spark or Glimmer, one call). Code merges the two; where they contradict, the
camera wins and says so. Any terminal the look is unsure of stops the learn: nothing is saved.
"""
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import hardware
from .compile_text import compile_plan
from .crosscheck import _colour_of, disagreements, merged
from .plan import ALLOWED_COLOURS, Plan, PlanError, validate_plan

log = logging.getLogger("assemvio.learn")
ROOT = Path(__file__).resolve().parent.parent
LEARNED_PLAN = ROOT / "config" / "plan_learned.json"
DEMO_PLAN = ROOT / "config" / "plan_demo.json"   # the rehearsed plan: learn mode never writes it
SHOW_S = 5.0   # the learned plan (or why it wasn't saved) stays on screen this long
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


@dataclass
class Learned:
    ok: bool
    plan: dict = None
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)


class Learner:
    """Key L. start(frame, view): the gate's hand/marker check, then the one look; True if it can be trusted.
    finish(narration): compile it (one call, none if empty), merge in code, validate. Nothing is saved
    unless both validate_plan and Plan.from_dict(board) accept the merged plan.
    look(frame, prompts) -> crosscheck.Look; speak(text) says it (and puts it on screen);
    ask: compile_plan's backend (None = ASSEMVIO_COMPILER's choice)."""

    def __init__(self, board, look, speak, ask=None, path=LEARNED_PLAN, clock=time.monotonic):
        self.board, self.look, self.speak, self.ask, self.clock = board, look, speak, ask, clock
        self.path = Path(path)
        if self.path.resolve() == DEMO_PLAN.resolve():
            raise ValueError(f"learn mode never overwrites {DEMO_PLAN.name}")
        self.observed, self.lines, self.until = None, [], 0.0

    @property
    def showing(self):
        """The lines to draw big on screen now: the learned plan, or the errors, for SHOW_S after a learn."""
        return self.lines if self.clock() < self.until else []

    def _show(self, lines):
        self.lines, self.until = list(lines), self.clock() + SHOW_S

    def start(self, frame, view):
        self.observed, self.lines = None, []
        if not view.ready:
            self.speak(f"Can't look yet: {view.reason}. Press L again.")
            return False
        try:
            look = self.look(frame, LEARN_PROMPTS)
        except Exception as e:   # budget, block ends not sure, a bad frame: the demo carries on
            log.info("learn look failed: %s: %s", type(e).__name__, e)
            self.speak("I couldn't look. Press L again.")
            return False
        observed, unsure = observed_map(look)
        log.info("learn look: observed %s, unsure %s", observed, unsure)
        if unsure:
            self.speak(unsure_message(unsure))
            return False
        self.observed = observed
        return True

    def cancel(self):
        self.observed = None

    def finish(self, narration):
        observed, self.observed = self.observed, None
        if observed is None:
            return Learned(False, errors=["press L first"])
        compiled, camera_only = {"steps": []}, False
        if narration.strip():
            try:
                compiled = compile_plan(narration.strip(), self.board, ask=self.ask)
            except Exception as e:   # CompileError, PlanError, the backend down or out of budget
                # The camera alone still knows what is where: steps in terminal order, no "why".
                log.info("narration not used (%s: %s); camera-only plan", type(e).__name__, e)
                camera_only = True
        plan, warnings = merge(observed, compiled)
        if camera_only:
            warnings = []   # merge's "you didn't mention" lines would blame a narration we never read
        for w in warnings:
            self.speak(w)
        errors = validate_plan(plan)
        if not errors:
            try:
                Plan.from_dict(plan, self.board)   # slots on this board, no slot filled twice
            except PlanError as e:
                errors = [str(e)]
        if errors:
            return self._refuse(errors, warnings)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan, indent=1) + "\n")
        tmp.replace(self.path)   # a crash mid-write never leaves half a plan behind
        log.info("learned plan saved to %s", self.path)
        n = len(plan["steps"])
        said = f"Learned {n} step{'s' if n != 1 else ''}" + (" from the camera." if camera_only else ".")
        if camera_only:
            said = f"Couldn't use narration. {said}"
        self.speak(said)
        self._show(([said] if camera_only else []) + [
            f"{s['id']}. {s['instruction']}" + (f"  Why: {s['why']}" if s.get("why") else "") for s in plan["steps"]])   # after speaking, so the 5 s start once the voice is done
        return Learned(True, plan, warnings)

    def _refuse(self, errors, warnings=()):
        log.info("learn refused: %s", errors)
        self.speak(f"Plan not saved: {errors[0]}")
        self._show(errors)
        return Learned(False, None, list(warnings), list(errors))
