"""One SAM look + the colour witness on the same frame decide a step (replaces pass_frames = 3 looks).

Builder, Oct 29: where SAM and colour (colour.py) agree, the verdict comes from that one observation; where
they disagree, look again. Two witnesses that find the wire in different ways (a segmentation mask vs a
colour threshold) agreeing on one frame stand in for three SAM looks at the same still scene, which were
never independent anyway.

Colour can only see red, blue and yellow wires; on any other part, black wires, or SAM's uncoloured "wire",
it abstains, and SAM's reading stands alone there. Each slot is then compared with E_k exactly as
StepVerifier does (wrong part, orientation, polarity, unexpected, missing).
"""
from dataclasses import dataclass

from .colour import WIRE_COLOURS
from .observe import Observation
from .verifier import StepVerifier, Verdict

SEEN_BY_COLOUR = {f"{c} wire" for c in WIRE_COLOURS}


@dataclass
class Look:
    sam: Observation
    colour: Observation
    crop: object = None    # the normalized board around the block (BGR), for ANSWER mode


def disagreements(sam, colour):
    """Slots where the witnesses differ, ignoring slots colour can't judge (SAM's part isn't a colour wire)."""
    out = []
    for slot in sorted(set(sam.occupied) | set(colour.occupied), key=lambda s: (len(s), s)):
        s = sam.occupied.get(slot)
        c = colour.occupied.get(slot)
        s_part, c_part = s.part if s else None, c.part if c else None
        if c_part is None and s_part is not None and s_part not in SEEN_BY_COLOUR:
            continue   # colour abstains
        if s_part != c_part:
            out.append(slot)
    return out


class CrossCheckVerifier:
    """update(Look) -> Verdict. The verdict words are StepVerifier's; the belief tracker is not used."""

    def __init__(self, plan, k):
        self._step = StepVerifier(plan, k)   # for E_k and the per-slot comparison
        self.expected, self.verification, self.confirmed = self._step.expected, self._step.verification, False

    def confirm(self):
        self.confirmed = True

    def update(self, look):
        expected = {s: e.part for s, e in self.expected.items()}
        obs = look.sam
        if obs.occluded:
            slots = ", ".join(sorted(obs.occluded))
            return Verdict("UNKNOWN", reason=f"can't see: {slots}", expected=expected)
        split = disagreements(obs, look.colour)
        if split:
            return Verdict("VERIFYING", reason=f"SAM and colour disagree: {', '.join(split)}", expected=expected)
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
