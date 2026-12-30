"""Learn mode (key L in mentor_demo): the expert builds once, presses L, types what they did, and Assemvio
writes config/plan_learned.json.

One look decides WHAT is WHERE: the shape check and the colour witness on the same frame,
 compared as crosscheck does. The narration decides only the ORDER and one
"why" per step (compile_plan: the local model, one call). Code merges the two; where they contradict, the
camera wins and says so. Any terminal the look is unsure of stops the learn: nothing is saved.
"""
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import hardware
from .compile_text import compile_plan
from .crosscheck import _colour_of, disagreements
from .events import log_event
from .plan import Plan, PlanError, allowed_colours, validate_plan

log = logging.getLogger("assemvio.learn")
ROOT = Path(__file__).resolve().parent.parent
LEARNED_PLAN = ROOT / "config" / "plan_learned.json"
DEMO_PLAN = ROOT / "config" / "plan_demo.json"   # the rehearsed plan: learn mode never writes it
MAX_WORDS = 8   # a spoken line is short; anything longer goes on screen only
SHOW_S = 5.0   # the learned plan (or why it wasn't saved) stays on screen this long


def _order(slot):
    return (len(slot), slot)


def _number(slot):
    return slot[1:] if slot[:1] == "T" and slot[1:].isdigit() else slot


def observed_map(look):
    """({slot: part}, unsure slots in terminal order) from one crosscheck.Look, judged as a novice check is:
    the shape check's own parts (never filled in from the colour witness) against the colour witness. Where they split
    on a terminal, the terminal is UNSURE: neither side wins. So are a bare shape check "wire" with no colour, a low
    the shape check score and an occluded slot. There is no second look in learn mode, so a split a recheck would settle
    in novice mode is also UNSURE here; the expert answers it (Learner.question)."""
    obs = look.shape
    unsure = set(obs.occluded)
    unsure |= {s for s in obs.occupied if look.shape.scores.get(s, 1.0) < hardware.SHAPE_MIN_SCORE}
    unsure |= set(disagreements(obs, look.colour))
    unsure |= {s for s, seen in obs.occupied.items() if _colour_of(seen.part) is None}
    observed = {s: seen.part for s, seen in sorted(obs.occupied.items(), key=lambda kv: _order(kv[0]))
                if s not in unsure}
    return observed, sorted(unsure, key=_order)


def question_for(slot, saw_wire):
    """The on-screen question for one UNSURE terminal. The expert may type any colour this connector can check;
    "none" leaves it empty."""
    colours = "/".join(allowed_colours())
    if saw_wire:
        return f"{slot}: I see a wire, not sure of colour. Type {colours}."
    return f"{slot}: I can't tell what is there. Type {colours}, or none."


NO_WIRES = "I don't see any wires yet. Build it first, then press L."
GENERIC = "I couldn't make a plan from that. Build it again, then press L."


def _plain_one(error):
    """One validate_plan / Plan.from_dict message in words for the expert; GENERIC for anything unrecognised."""
    if "non-empty 'steps'" in error:
        return NO_WIRES
    if m := re.search(r"terminal '(T\d+)' is not one of", error):
        return f"Terminal {m.group(1)[1:]} isn't on this block."
    if m := re.search(r"Colour (\w+) can't be verified", error):
        return f"I can't check {m.group(1)} wires."
    if "is not one of ['red'" in error or "a wire needs a colour" in error:
        *most, last = allowed_colours()
        return f"I can only check {', '.join(most)} and {last} wires."
    if m := re.search(r"slot '(T\d+)' is already filled", error):
        return f"Terminal {m.group(1)[1:]} is used twice."
    return GENERIC


def plain(errors):
    """The errors in plain words, each once, in order. Raw text (step numbers, lists, dicts) never reaches the
    screen; the raw errors stay in Learned.errors and the log."""
    out = []
    for e in errors:
        text = _plain_one(e)
        if text not in out:
            out.append(text)
    return out


def _instruction(slot, part):
    return f"{part[:1].upper()}{part[1:]} into terminal {_number(slot)}."


def _norm(part):
    """A part name for comparing: the model may write "Red wire" where the camera says "red wire"."""
    return " ".join(part.lower().split())


def merge(observed, compiled):
    """(plan dict, warnings). Terminals and colours come from observed; step order, human steps and each step's
    "why" from compiled (compile_plan's answer to the narration). Instructions are rewritten from what was seen,
    since the model's words may name the wrong terminal. Rules, all in code:
      - a narrated placement that matches observed exactly keeps its terminal (claimed before anything else);
      - else the same part at another unclaimed terminal (first in terminal order): "You said T4, I saw T3.";
      - else something else at the narrated terminal: the seen part, with a warning;
      - else nothing seen for it: left out, with a warning;
      - observed wires the narration never placed: appended in terminal order.
    Part names are compared (and written) in lower case, whitespace-collapsed: "Red wire" is "red wire"."""
    steps, warnings = [], []
    observed = {slot: _norm(part) for slot, part in observed.items()}
    used = {p["slot"] for s in compiled["steps"] for p in s["place"] if observed.get(p["slot"]) == _norm(p["part"])}
    for s in compiled["steps"]:
        why = s.get("why", "")
        if not s["place"]:   # a human step (tighten, test): the camera has nothing to say about it
            steps.append({"instruction": s["instruction"], "place": [], "verification": s["verification"], "why": why})
            continue
        slots = []
        for p in s["place"]:
            slot, part = p["slot"], _norm(p["part"])
            if observed.get(slot) == part:
                slots.append(slot)
                continue
            alt = next((t for t in sorted(observed, key=_order) if t not in used and observed[t] == part), None)
            if alt is not None:
                warnings.append(f"You said {slot}, I saw {alt}. Using {alt}.")
            elif slot in observed and slot not in used:
                alt = slot
                warnings.append(f"{slot} has {observed[slot]}, not {part}.")
            else:
                warnings.append(f"No {part} in {slot}. Left it out.")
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
            warnings.append(f"Added {observed[t]} in {t} as step {len(steps)}.")
    return {"steps": [{"id": i, **s} for i, s in enumerate(steps, 1)]}, warnings


@dataclass
class Learned:
    ok: bool
    plan: dict = None
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    loaded: object = None   # the saved plan as a Plan (validated against the board), for the mentor to run now
    pending: bool = False   # not saved yet: an UNSURE terminal waits for the expert's typed answer


class Learner:
    """Key L. start(frame, view): the gate's hand/marker check, then the one look; True if it can be trusted.
    finish(narration): compile it (one call, none if empty), merge in code, validate. Nothing is saved
    unless both validate_plan and Plan.from_dict(board) accept the merged plan.
    look(frame) -> crosscheck.Look; speak(text) says it (and puts it on screen);
    ask: compile_plan's backend (None = the local model)."""

    def __init__(self, board, look, speak, ask=None, path=LEARNED_PLAN, clock=time.monotonic):
        self.board, self.look, self.speak, self.ask, self.clock = board, look, speak, ask, clock
        self.path = Path(path)
        if self.path.resolve() == DEMO_PLAN.resolve():
            raise ValueError(f"learn mode never overwrites {DEMO_PLAN.name}")
        self.observed, self.lines, self.until = None, [], 0.0
        self.unsure, self.narration = [], None   # [(slot, saw a wire)] waiting for the expert; the narration so far

    @property
    def showing(self):
        """The lines to draw big on screen now: the learned plan, or the errors, for SHOW_S after a learn."""
        return self.lines if self.clock() < self.until else []

    def _say(self, text):
        """Speak text, whole sentences only and at most MAX_WORDS words in all: a long line is cut after the last
        sentence that fits (the full text belongs on screen, via _show)."""
        out, count = [], 0
        for sentence in re.findall(r"[^.!?]+[.!?]?", text):
            n = len(sentence.split())
            if count + n > MAX_WORDS:
                break
            out.append(sentence.strip())
            count += n
        self.speak(" ".join(out) if out else " ".join(text.split()[:MAX_WORDS]))

    def _show(self, lines):
        self.lines, self.until = list(lines), self.clock() + SHOW_S

    def start(self, frame, view):
        self.observed, self.lines, self.unsure = None, [], []
        if not view.ready:
            if getattr(view, "zoomed_out", False):   # short, and not fixed by waiting: say it as it is
                self._say(view.reason)
                self._show([view.reason])
                return False
            self._say("Can't look yet. Press L again.")
            self._show([f"Can't look yet: {view.reason}."])   # the reason is long: on screen, not spoken
            return False
        if not getattr(view, "all_markers", True):
            # With one covered, a wire can read one hole over. The questions ask the expert for its colour, never its
            # hole, so that would be saved.
            self._say("Uncover all the corner markers. Press L again.")
            self._show(["Learning needs all the corner markers in view."])
            return False
        try:
            look = self.look(frame)
        except Exception as e:   # budget, block ends not sure, a bad frame: the demo carries on
            log.info("learn look failed: %s: %s", type(e).__name__, e)
            self._say("I couldn't look. Press L again.")
            return False
        observed, unsure = observed_map(look)
        log.info("learn look: observed %s, unsure %s", observed, unsure)
        self.observed, self.narration = observed, None
        self.unsure = [(s, s in look.shape.occupied or s in look.colour.occupied) for s in unsure]   # (slot, saw a wire)
        return True

    @property
    def question(self):
        """The question for the first UNSURE terminal, or None when every terminal is settled."""
        return question_for(*self.unsure[0]) if self.unsure else None

    def answer(self, text):
        """The expert's typed answer for the first UNSURE terminal: a colour (allowed_colours) puts that wire there,
        none leaves it empty. True if taken; anything else is refused and the question stays."""
        word = text.strip().lower()
        if not self.unsure or (word not in allowed_colours() and word != "none"):
            return False
        slot, _ = self.unsure.pop(0)
        if word != "none":
            self.observed[slot] = f"{word} wire"
        return True

    def cancel(self):
        self.observed, self.unsure, self.narration = None, [], None

    def finish(self, narration=None):
        """narration None: the one typed before the expert answered the questions. While a terminal is still
        UNSURE nothing is compiled or saved: the result is pending, and the question is the learner's."""
        if self.observed is None:
            return Learned(False, errors=["press L first"])
        if narration is not None:
            self.narration = narration
        if self.unsure:
            return Learned(False, pending=True)
        observed, narration, self.observed, self.narration = self.observed, self.narration or "", None, None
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
            self._say(w)
        errors, loaded = validate_plan(plan), None
        if not errors:
            try:
                loaded = Plan.from_dict(plan, self.board)   # slots on this board, no slot filled twice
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
        log_event("learn", None, steps=n)
        steps = f"{n} step{'s' if n != 1 else ''}"
        # Spoken: just the count. The plan itself, and why the narration wasn't used, are on screen only.
        self._say(f"Camera only. Learned {steps}." if camera_only else f"Learned {steps}.")
        self._show(([f"Couldn't use narration. Learned {steps} from the camera."] if camera_only else []) + [
            f"{s['id']}. {s['instruction']}" + (f"  Why: {s['why']}" if s.get("why") else "") for s in plan["steps"]])   # after speaking, so the 5 s start once the voice is done
        return Learned(True, plan, warnings, loaded=loaded)

    def _refuse(self, errors, warnings=()):
        log.info("learn refused: %s", errors)
        self._say("Plan not saved.")
        self._show(plain(errors))
        return Learned(False, None, list(warnings), list(errors))
