"""What each wire looked like when the camera read it, and whether its hole still looks the same.

Two separate things, never mixed: what was seen (a time, a step and a photo) and what is known now. Nothing here
can pass a step. A remembered wire is one the camera can't read now; it only says what was seen, and when.

take() keeps a small picture of the wires in front of the connector, straightened in the connector's own frame, so
moving the camera, the sheet or the connector a little doesn't count as a change. changed() compares one hole in two of them:

  - Only looks the mentor checked are compared (still, no hand in view), so a hand passing through is never seen.
  - Paper is levelled first and the wire is followed sideways up to SHIFT_MM, so soft shadows and a nudged wire mostly
    don't count. The plug (near the face) and the coloured wire past it are both compared, both ways round.
  - The first picture is kept, never the previous one, so slow drift adds up.
  - In doubt it is a change: no picture, or a connector put down elsewhere, changes every hole.

LIMIT was set on the bench photos of Dec 29-30, 2026 (docs/WIRE_MEMORY.md has the numbers). It can't see a wire
swapped for another of the same colour, or a wire pulled back a little.
"""
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from .shape import MARGIN_MM, PX, _front

SCALE = 5                                  # px per mm of the picture kept
LIMIT = 12.0                               # colour distance (Lab units, lightness weighted) that is a change
BANDS_MM = ((1, 4), (4, 7), (9.5, 12.5), (12.5, 15.5))   # in front of the face: the plug twice, then the wire twice
HALF_MM = 1.0                              # half the width compared, around the wire
SHIFT_MM = 2.0                             # a wire this far sideways is still the same wire
LANE = 0.36                                # of a pitch either side of the hole: where its wire is looked for
LIGHTNESS = 0.6                            # weight of lightness against colour: shadows are mostly lightness
MOVED_MM, TURNED_DEG = 15.0, 15.0          # still scenes measured up to 7 mm apart with a corner marker covered

SEEN, REMEMBERED, RECHECK = "seen", "remembered", "recheck"
LEAD, WRONG, UNREAD = "lead", "wrong", "unread"


@dataclass(frozen=True)
class Scene:
    picture: np.ndarray     # Lab, levelled on the paper, SCALE px per mm
    holes: dict             # terminal -> mm along the block from its hole-1 end
    pitch_mm: float
    p0: tuple               # where the connector was, board mm
    angle_deg: float

    @classmethod
    def of(cls, front, holes, pitch_mm, p0, angle_deg):
        """From shape._front's picture of the paper in front of the block (PX px per mm)."""
        small = cv2.resize(front, None, fx=SCALE / PX, fy=SCALE / PX, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        lab = cv2.GaussianBlur(lab, (0, 0), 0.3 * SCALE)
        light = lab[..., 0]
        paper = cv2.GaussianBlur(cv2.dilate(light, np.ones((31, 31), np.uint8)), (0, 0), 2 * SCALE)
        picture = np.dstack([(light - paper) * LIGHTNESS, lab[..., 1], lab[..., 2]])
        return cls(picture, dict(holes), float(pitch_mm), tuple(float(v) for v in p0), float(angle_deg))


def take(norm, pose, block, px_per_mm):
    """The Scene of one checked frame (photo.perceive's board picture and block pose)."""
    holes = {f"T{i}": block.hole1_mm + (i - 1) * block.pitch_mm for i in range(1, block.holes + 1)}
    return Scene.of(_front(norm, pose, px_per_mm), holes, block.pitch_mm, pose.p0, pose.angle_deg)


def _one_way(a, b, slot):
    """The worst band's distance from a's wire at slot to the best match for it in b."""
    centre = round((MARGIN_MM + a.holes[slot]) * SCALE)
    lane, half, shift = int(LANE * a.pitch_mm * SCALE), int(HALF_MM * SCALE), int(SHIFT_MM * SCALE)
    worst = 0.0
    for y0, y1 in BANDS_MM:
        rows = slice(int(y0 * SCALE), int(y1 * SCALE))
        pa, pb = a.picture[rows].mean(axis=0), b.picture[rows].mean(axis=0)
        paper = np.percentile(pa[centre - lane:centre + lane + 1, 0], 80)
        stands_out = (paper - pa[:, 0]) + np.hypot(*(pa[:, 1:] - np.median(pa[:, 1:], axis=0)).T)
        stands_out = np.convolve(stands_out, np.ones(SCALE) / SCALE, "same")
        x = centre - lane + int(np.argmax(stands_out[centre - lane:centre + lane + 1]))
        wire = pa[x - half:x + half + 1]
        worst = max(worst, min(float(np.linalg.norm(wire - pb[x + d - half:x + d + half + 1], axis=1).mean())
                               for d in range(-shift, shift + 1)))
    return worst


def difference(a, b, slot):
    """How different the hole looks in two Scenes: under 5 for most looks at one still scene, over LIMIT is a change."""
    return max(_one_way(a, b, slot), _one_way(b, a, slot))


def changed(a, b, slot):
    """True unless both Scenes show the hole looking the same."""
    if a is None or b is None or slot not in a.holes or slot not in b.holes:
        return True
    turned = abs((a.angle_deg - b.angle_deg + 180) % 360 - 180)
    if np.hypot(a.p0[0] - b.p0[0], a.p0[1] - b.p0[1]) > MOVED_MM or turned > TURNED_DEG:
        return True
    return difference(a, b, slot) > LIMIT


@dataclass
class Wire:
    part: str               # what the plan wants there
    now: str = UNREAD       # what is known after the last check
    first: dict = None      # {"at", "step"}: the check that first read it right. Never erased
    last: dict = None       # the latest check that did
    history: list = field(default_factory=list)   # {"at", "step", "what"}: each time it was seen, changed or wrong
    scene: Scene = None     # the hole as it looked at `last`
    stale: bool = False     # something may have disturbed it since `last`; only a new reading clears this


class WireMemory:
    """One unit's wires: {terminal: Wire}."""

    def __init__(self, now=datetime.now):
        self.now, self.wires = now, {}

    def update(self, expected, states, scene, step, leads=()):
        """After one check. expected: {terminal: part}. states: {terminal: CrossCheckVerifier state} as the camera itself
        read it, with no lead's word in it. leads: the terminals that rest on a lead's word."""
        stamp = {"at": self.now().isoformat(timespec="seconds"), "step": step}
        for slot, part in expected.items():
            wire = self.wires.get(slot)
            if wire is None or wire.part != part:
                wire = self.wires[slot] = Wire(part)
            state = states.get(slot)
            if state == "PASS":
                if wire.first is None or wire.stale:
                    wire.history.append({**stamp, "what": "seen" if wire.first is None else "seen again"})
                wire.first, wire.last = wire.first or stamp, stamp
                wire.scene, wire.stale, wire.now = scene, False, SEEN
                continue
            if state in ("FAIL", "INCOMPLETE"):
                if wire.now != WRONG:
                    wire.history.append({**stamp, "what": "wrong"})
                wire.stale, wire.now = True, WRONG
                continue
            if wire.first is not None and not wire.stale and changed(wire.scene, scene, slot):
                self._stale(wire, stamp, "changed")
            wire.now = (LEAD if slot in leads else UNREAD if wire.first is None
                        else RECHECK if wire.stale else REMEMBERED)

    def disturbed(self, why, step=None):
        """Nothing seen so far can be taken as still so (the camera was gone)."""
        stamp = {"at": self.now().isoformat(timespec="seconds"), "step": step}
        for wire in self.wires.values():
            if wire.first is not None and not wire.stale:
                self._stale(wire, stamp, why)
                wire.now = RECHECK

    @staticmethod
    def _stale(wire, stamp, what):
        wire.stale = True
        wire.history.append({**stamp, "what": what})
