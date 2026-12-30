"""One shape check look + the colour witness on the same frame decide a step (replaces pass_frames = 3 looks).

Builder, Oct 29: where shape and colour (colour.py) agree, the verdict comes from that one observation; where
they disagree, look again. They are compared on occupancy first (which terminals hold a wire), then on colour
only where both name one; each wire's colour is the shape check's body colour if it has one, else the colour witness's.
Two witnesses that find the wire in different ways (sharp edges vs a
colour threshold) agreeing on one frame stand in for three shape check looks at the same still scene, which were
never independent anyway.

Colour can only see red, blue and yellow wires; on any other part, black wires, or the shape check's uncoloured "wire",
it abstains, and the shape check's reading stands alone there. Each slot is then compared with E_k exactly as
StepVerifier does (wrong part, orientation, polarity, unexpected, missing).
"""
from dataclasses import dataclass

from . import hardware
from .colour import WIRE_COLOURS
from .observe import Observation, Seen
from . import stability
from .verifier import StepVerifier, Verdict



DISAGREE = "shape and colour disagree:"   # Verdict.reason prefix; the slots follow, first one first
# UNSURE (P2-8): Verdict.reason is UNSURE_PREFIX, the terminals (first one first), then why in brackets.
UNSURE_PREFIX = "not sure about:"
NOT_SEATED = "not pushed in all the way"
NOT_RECOGNISED = "a wire unlike any it was taught"
SCENE_CHANGED = "scene changed during check"   # a vote whose looks are not of the same scene


@dataclass
class Look:
    shape: Observation
    colour: Observation
    crop: object = None    # the normalized board around the block (BGR), for ANSWER mode
    # Which check this result answers (P2-4): the step it was asked for, sha256(frame bytes)[:12], and
    # time.monotonic() when the frame was taken. The mentor applies it only to that same step.
    step_id: int = None
    frame_id: str = None
    t_monotonic: float = None
    # Every wire end either witness measured, in board mm: (witness "shape" | "colour", part, (x, y)). The vote
    # compares them across looks (stability.py); None for a look that carries none.
    ends: tuple = None
    scene: object = None   # memory.Scene: what the wires looked like, to tell later whether a hole changed


def _colour_of(part):
    """'red' for 'red wire'; None for an uncoloured 'wire' or a part that isn't a wire."""
    words = part.split()
    return words[0] if len(words) == 2 and words[1] == "wire" else None


def _colour_cant_see(part):
    """Black wires, other colours the witness doesn't look for, and parts that aren't wires."""
    if part.split()[-1] != "wire":
        return True
    c = _colour_of(part)
    return c is not None and c not in WIRE_COLOURS


def disagreements(shape, colour):
    """Slots where the witnesses differ (builder, Oct 29): occupancy first (does a terminal hold a wire?), then
    colour only where both name one. Slots holding something colour can't see are not compared."""
    out = []
    for slot in sorted(set(shape.occupied) | set(colour.occupied), key=lambda s: (len(s), s)):
        s = shape.occupied[slot].part if slot in shape.occupied else None
        c = colour.occupied[slot].part if slot in colour.occupied else None
        if s is not None and c is None and _colour_cant_see(s):
            continue   # colour abstains
        if (s is None) != (c is None):
            out.append(slot)   # one witness sees a wire there, the other doesn't
        elif s is not None and _colour_of(s) and _colour_of(c) and _colour_of(s) != _colour_of(c):
            out.append(slot)   # both name a colour, and they differ
    return out


def merged(shape, colour):
    """The shape check's observation with each wire's colour from the shape check's body if it has one, else from the colour witness."""
    occupied = {}
    for slot, seen in shape.occupied.items():
        c = colour.occupied.get(slot)
        if seen.part == "wire" and c is not None:
            seen = Seen(c.part, seen.theta_deg, seen.direction_deg)
        occupied[slot] = seen
    return Observation(occupied, set(shape.occluded))


class CrossCheckVerifier:
    """update(Look) -> Verdict. The verdict words are StepVerifier's; the belief tracker is not used."""

    def __init__(self, plan, k):
        self._step = StepVerifier(plan, k)   # for E_k and the per-slot comparison
        self.expected, self.verification, self.confirmed = self._step.expected, self._step.verification, False

    def confirm(self):
        self.confirmed = True

    def slot_results(self, look):
        """{slot: (state, error)} for one full look, one state per terminal that matters (expected, or holding
        something either witness saw): PASS (both witnesses agree it is right), FAIL (they agree it is wrong;
        error is the structured mismatch), UNSURE (they disagree, or the shape check is not confident), INCOMPLETE
        (expected and empty), UNKNOWN (occluded, or a polarity mark not seen). A terminal is PASS only where the
        witnesses agree, so neither one alone can pass it (colour abstains only where it cannot see at all)."""
        obs = merged(look.shape, look.colour)
        split = set(disagreements(obs, look.colour))
        out = {}
        slots = set(self.expected) | set(obs.occupied) | set(look.colour.occupied) | set(obs.occluded)
        for slot in sorted(slots, key=lambda s: (len(s), s)):
            if slot in obs.occluded:
                out[slot] = ("UNKNOWN", None)
            elif slot in split or (slot in obs.occupied
                                   and look.shape.scores.get(slot, 1.0) < hardware.SHAPE_MIN_SCORE):
                out[slot] = ("UNSURE", None)
            else:
                kind, err = self._step._evidence(slot, obs)
                if kind == "mismatch":
                    out[slot] = ("FAIL", err)
                elif kind == "missing":
                    out[slot] = ("INCOMPLETE", None)
                elif kind == "unseen_mark":
                    out[slot] = ("UNKNOWN", None)
                elif slot in obs.occupied:
                    out[slot] = ("PASS", None)
        return out

    def vote(self, looks, before=None):
        """(Verdict, tally lines) from several full looks at the same step: each terminal goes by majority of
        its states (more than half the looks; no majority is UNSURE), so a PASS needs at least 2 of 3 looks
        agreeing on PASS. A terminal a look has nothing on (not expected, nobody saw a wire) counts as PASS
        there: it is empty, as it should be. The step is FAIL > UNKNOWN > UNSURE > INCOMPLETE > PASS.

        Two hard rules, before and after the majority. First the scene guard (stability.py) over `before` (the
        look that disagreed) and the voting looks: if the scene changed, the vote is UNSURE, "scene changed
        during check", and no majority is taken. Then a PASS also needs at least 2 looks that are wholly PASS
        (every terminal, both witnesses agreeing), whatever the per-terminal majorities add up to."""
        expected = {s: e.part for s, e in self.expected.items()}
        moved = stability.changed(([before] if before is not None else []) + list(looks))
        if moved:
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(moved)} ({SCENE_CHANGED})",
                           expected=expected), [SCENE_CHANGED]
        per = [self.slot_results(look) for look in looks]
        final, tally = {}, []
        for slot in sorted(set().union(*per), key=lambda s: (len(s), s)):
            states = [r[slot][0] if slot in r else "PASS" for r in per]
            counts = {st: states.count(st) for st in sorted(set(states))}
            win = next((st for st, n in counts.items() if n * 2 > len(states)), "UNSURE")
            final[slot] = win
            shown = ", ".join(f"{st} {n}" for st, n in sorted(counts.items(), key=lambda c: (-c[1], c[0])))
            tally.append(f"{slot}: {shown} → {win}")
        of = lambda state: [s for s, st in final.items() if st == state]
        if of("FAIL"):
            errors = [next(r[s][1] for r in per if s in r and r[s][0] == "FAIL") for s in of("FAIL")]
            return Verdict("FAIL", errors, of("INCOMPLETE"), reason="mistake seen by both (vote)",
                           expected=expected), tally
        if of("UNKNOWN"):
            return Verdict("UNKNOWN", missing=of("INCOMPLETE"), reason=f"can't see: {', '.join(of('UNKNOWN'))}",
                           expected=expected), tally
        if of("UNSURE"):
            return Verdict("UNSURE", missing=of("INCOMPLETE"),
                           reason=f"{UNSURE_PREFIX} {', '.join(of('UNSURE'))} (vote: {'; '.join(tally)})",
                           expected=expected), tally
        if of("INCOMPLETE"):
            return Verdict("INCOMPLETE", missing=of("INCOMPLETE"),
                           reason=f"waiting for: {', '.join(of('INCOMPLETE'))}", expected=expected), tally
        whole = sum(1 for r in per if r and all(st == "PASS" for st, _ in r.values()))
        if whole < 2:   # per-terminal majorities can pass while no two looks passed everything together
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(final) or '?'} (only {whole} of "
                                            f"{len(looks)} looks passed on every terminal)", expected=expected), tally
        return Verdict("PASS", reason=f"step verified (vote of {len(looks)})", expected=expected), tally

    def update(self, look, recheck=False):
        """recheck: this look is the automatic second look after a VERIFYING one (mentor.MAX_RECHECKS)."""
        expected = {s: e.part for s, e in self.expected.items()}
        obs = merged(look.shape, look.colour)
        if obs.occluded:
            slots = ", ".join(sorted(obs.occluded))
            return Verdict("UNKNOWN", reason=f"can't see: {slots}", expected=expected)
        order = lambda s: (len(s), s)
        low = sorted((s for s in obs.occupied if look.shape.scores.get(s, 1.0) < hardware.SHAPE_MIN_SCORE), key=order)
        loose = [s for s in low if s in look.shape.loose and s in self.expected
                 and self.expected[s].part == obs.occupied[s].part]   # never tell them to push in a wrong wire
        if loose:   # said first: pushing it in may settle the rest
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(loose)} ({NOT_SEATED})", expected=expected)
        strange = [s for s in low if s in look.shape.unknown]
        if strange:   # a wire is there, so this must not sound like an empty or unreadable hole
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(strange)} ({NOT_RECOGNISED})", expected=expected)
        if low:   # a strip the shape check itself doubts: another look at the same still view won't settle it
            why = ", ".join(f"{s} {look.shape.scores[s]:.2f}" for s in low)
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(low)} (shape score {why} < "
                                            f"{hardware.SHAPE_MIN_SCORE:g})", expected=expected)
        split = disagreements(obs, look.colour)
        if split and recheck:   # still split on the second look: say which terminal, never pass it
            return Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {', '.join(split)} (shape and colour still disagree "
                                            f"after the recheck)", expected=expected)
        if split:
            return Verdict("VERIFYING", reason=f"{DISAGREE} {', '.join(split)}", expected=expected)
        errors, missing, unknown = [], [], []
        for slot in sorted(set(self.expected) | set(obs.occupied), key=lambda s: (len(s), s)):
            kind, err = self._step._evidence(slot, obs)
            if kind == "mismatch":
                errors.append(err)
            elif kind == "missing":
                missing.append(slot)
            elif kind == "unseen_mark":
                unknown.append(slot)
        if errors:
            return Verdict("FAIL", errors, missing, reason="mistake seen by both", expected=expected)
        if unknown:
            return Verdict("UNKNOWN", missing=missing, reason=f"can't see: {', '.join(unknown)}", expected=expected)
        if missing:
            return Verdict("INCOMPLETE", missing=missing, reason=f"waiting for: {', '.join(missing)}",
                           expected=expected)
        if self.verification == "human" and not self.confirmed:
            return Verdict("UNKNOWN", reason="camera can't verify this step, worker must confirm", expected=expected)
        return Verdict("PASS", reason="step verified", expected=expected)
