"""Mentor: say a step, wait for "done", check it with the camera, say the fix or the next step.

    say_instruction(step, verdict) -> words     the only place words are made (the language model replaces it)
    ViewGate.assess(frame) -> View               is this frame good enough to check?
    Mentor.key("n" | "r" | "c"), Mentor.frame(frame, view)

Steps with verification "human" advance only on key c ("I confirmed it"); n never checks them with the camera,
and no auto-advance (ahead-of-plan included) passes an unconfirmed one.

When it looks (builder's calls, Oct 28): the shape check runs only after the worker says the step is done (key n), and
only on a frame that has been still for STILL_S, shows all four markers, and has no hand on the board. Each
n press gets at most MAX_RECHECKS automatic re-looks; after that the worker presses n again. A short tick
(voice/cue.py) starts as each shape check does and plays during it, so the pause has a sound.

One shape check look and the colour witness on the same frame decide (crosscheck.py; builder, Oct 29). Rechecks
only follow VERIFYING, which now means the two witnesses disagreed.
INCOMPLETE is not rechecked here, unlike loop.CheckLoop: there the gate fires on any change, here the
worker said "done", so an empty slot is an answer ("I don't see it yet"), and the same still scene would
only say the same thing again.
"""
import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .answer import NOT_SURE, build_context
from .events import log_event
from .block import Block, BlockUnsure, find_block
from .board import _dictionary
from .budget import BudgetExceeded
from .normalize import normalize_paper, too_dim, warp_board
from . import hardware, memory
from .crosscheck import DISAGREE, NOT_RECOGNISED, NOT_SEATED, SCENE_CHANGED, UNSURE_PREFIX, CrossCheckVerifier
from .observe import Seen
from .verifier import Verdict
from .vote import Vote

log = logging.getLogger("assemvio.mentor")

MAX_RECHECKS = 1      # per n press (builder, Oct 29): one more look when shape and colour disagree.
STILL_S = 1.0         # the frame must have been still this long before the shape check sees it
# Mean absolute grey-level change, on a 160 px wide copy, that counts as motion. Sensor noise averages
# out to well under 1 level at that size; a hand moving through the view is tens. A guess: tune on the rig.
STILL_TAU = 3.0
STILL_WIDTH = 160

# Hand check, on the paper-normalized board at GATE_PX_PER_MM. A pixel is "not paper" if any channel is more
# than NOT_PAPER_DEV from the LOCAL paper colour: the median of a BG_MM window around it. One paper target
# (190) was not enough: on Oct 29 the lamp's falloff left paper at the board's edge ~60 levels off it, and the
# gate saw a 200-580 mm2 "not paper" band there and said "hand in view". A 60 mm window follows smooth lamp
# gradients but not a finger (a 25 mm finger covers under half of it). The terminal block, found by color where it is now (grown by
# BLOCK_GROW_MM to cover its shrouds and plugs), and the markers (+ MARKER_MARGIN_MM) are ignored. An
# opening of OPEN_MM wipes out wires and printed lines (1-2 mm wide). What survives is a hand only if it is
# WIDE (builder, Oct 29): at least THIN_MM across at its widest (a wire with its shadow is ~6 mm, a fingertip
# ~15 mm; thinner things are never hands), and either EDGE_WIDTH_MM wide where it crosses the board edge (a
# hand reaches in from outside) or HAND_MIN_MM2 in area. No real photo with a hand yet: tune on one.
GATE_PX_PER_MM = 2
NOT_PAPER_DEV = 60
BG_MM = 60
BLOCK_GROW_MM = 10
MARKER_MARGIN_MM = 2
OPEN_MM = 5
THIN_MM = 10.0
EDGE_WIDTH_MM = 15.0
EDGE_MM = 1.0     # within this of the board border counts as crossing the edge
HAND_MIN_MM2 = 400

PROBLEMS = {"FAIL", "INCOMPLETE", "UNKNOWN", "UNSURE"}

# PL-1: the moment n (or voice "check") is pressed, before the view settles or the shape check starts, the worker sees and
# hears that it was taken. Shown with an ellipsis (still going), said as a plain word (TTS reads "…" oddly).
CAMERA_LOST_SAID = "Camera lost. Reconnecting."
CHECKING_SHOWN, CHECKING_SAID = "Checking…", "Checking."
# The vote (shape and colour disagreed): the worker hears and sees once that it is looking again.
AGAIN_SHOWN, AGAIN_SAID = "Checking again…", "Checking again."
VOTE_FRAMES = 3       # fresh full looks per disagreement: at most this many extra looks
VOTE_GAP_S = 0.3      # each fresh frame at least this long after the previous capture
VOTE_WAIT_S = 5.0     # all the time the vote may spend waiting for a clear view; then UNSURE


# ---------------------------------------------------------------- words

def _terminal(slot):
    return f"terminal {slot[1:]}" if slot[:1] == "T" and slot[1:].isdigit() else slot


def _placement_words(step):
    return " ".join(f"{p.part[:1].upper()}{p.part[1:]} into {_terminal(s)}." for s, p in step.place.items())


def _cap(text):
    return text[:1].upper() + text[1:]


def _number(slot):
    return slot[1:] if slot[:1] == "T" and slot[1:].isdigit() else slot


def _fix(verdict):
    """One action for a FAIL, at most 8 words (builder, Oct 29). Priority: a misplaced part whose own slot is
    empty (one move fixes both, and names the empty slot); a part with no place yet comes out; a wrong part
    with nowhere to go is named by what the slot needs; a turned part is turned."""
    errors = sorted(verdict.errors, key=lambda e: (len(e["slot"]), e["slot"]))
    for e in errors:
        if e["kind"] in ("wrong_part", "unexpected"):
            home = next((s for s, part in sorted(verdict.expected.items())
                         if part == e["observed"] and s != e["slot"]), None)
            if home in verdict.missing:
                return f"Move {e['observed']} from {_terminal(e['slot'])} to {_number(home)}."
    for e in errors:
        if e["kind"] == "unexpected":
            return f"Take {e['observed']} out of {_terminal(e['slot'])}."
    for e in errors:
        if e["kind"] == "wrong_part":
            return f"{_cap(_terminal(e['slot']))} needs the {e['expected']}."
    return f"Turn the part in {_terminal(errors[0]['slot'])}."   # orientation or polarity


def say_instruction(step, verdict=None):
    """The words for a step: its instruction (verdict None), or what the verdict on it means.

    Templates for now. The language model replaces this function with the same arguments and a string back; the
    verdict's structured errors and expected map are what it puts into words. Code has already decided
    everything said here. A fix is one action of at most 8 words; the worker hears the next one after the
    next check."""
    if verdict is None:
        return step.instruction or _placement_words(step)
    if verdict.state == "PASS":
        return f"Step {step.id} done."
    if verdict.state == "FAIL":
        return _fix(verdict)
    if verdict.state == "INCOMPLETE":
        s = verdict.missing[0]
        part = verdict.expected.get(s) or (step.place[s].part if s in step.place else None)
        return f"{_cap(_terminal(s))} is empty: add {part}." if part else f"{_cap(_terminal(s))} is empty."
    if verdict.state == "UNSURE" and SCENE_CHANGED in verdict.reason:   # a vote over looks of different scenes
        return "Something moved during the check. Press n again."
    if verdict.state == "UNSURE":   # never a pass: name the terminal and let the worker look (P2-8)
        first = verdict.reason[len(UNSURE_PREFIX):].split("(")[0].split(",")[0].strip()
        if NOT_SEATED in verdict.reason:
            return f"Push the wire at {_terminal(first)} fully in."
        if NOT_RECOGNISED in verdict.reason:
            return f"I don't recognise the wire at {_terminal(first)}."
        return f"Not sure about {_terminal(first)}. Check it."
    if verdict.state == "UNKNOWN" and verdict.reason.startswith("can't see:"):
        first = verdict.reason.split(":", 1)[1].split(",")[0].strip()
        return f"Not sure: clear {_terminal(first)}, press n."
    if verdict.state == "UNKNOWN":
        return "Not sure: camera can't check this."
    if verdict.state == "VERIFYING" and verdict.reason.startswith(DISAGREE):
        # The witnesses still disagree after the recheck (builder, Oct 29): point at the terminal, don't loop.
        first = verdict.reason[len(DISAGREE):].split(",")[0].strip()
        return f"Not sure about {_terminal(first)}. Check it."
    return "Not sure yet. Press n again."   # VERIFYING with no rechecks left


# ---------------------------------------------------------------- view gate

@dataclass
class View:
    ready: bool
    reason: str
    H_board2img: object = None      # board mm -> camera px, when enough markers were seen (for the live overlay)
    pose: object = None   # the block's BlockPose at gate resolution, when found (for the live overlay)
    dim: bool = False     # the paper needed a gain above normalize.MAX_GAIN: colour abstains ("Light too dim")
    px_per_mm: float = None   # effective camera px per board mm, from the markers in this frame
    zoomed_out: bool = False  # px_per_mm below MIN_PX_PER_MM: too coarse to trust any check
    all_markers: bool = True  # False: one was covered and the connector's config allows that. Learn mode refuses it


def find_board(gray, board, found_out=None, min_markers=None):
    """(markers found, H_board2img) with H_board2img mapping board mm -> image px, or H_board2img None unless every board marker is seen
    (or min_markers of them, when given).
    found_out: a dict to fill with {marker id: its 4 corners in image px}."""
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary()).detectMarkers(gray)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())
                                    if int(i) in board.markers}
    if found_out is not None:
        found_out.update(found)
    if len(found) < (min_markers or len(board.markers)):
        return len(found), None
    ids = sorted(found)
    H_board2img, _ = cv2.findHomography(np.concatenate([board.marker_corners(k) for k in ids]),
                              np.concatenate([found[k] for k in ids]), cv2.RANSAC, 3.0)
    return len(found), H_board2img


class Stillness:
    """Seconds the view has been still. Compared with the frame that started the still spell (not the last
    frame), so a slow hand that changes little per frame still adds up to motion."""

    def __init__(self, tau=STILL_TAU, width=STILL_WIDTH, clock=time.monotonic):
        self.tau, self.width, self.clock = tau, width, clock
        self.ref, self.since = None, None

    def update(self, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h = max(1, round(gray.shape[0] * self.width / gray.shape[1]))
        small = cv2.resize(gray, (self.width, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        now = self.clock()
        if self.ref is None or float(np.abs(small - self.ref).mean()) > self.tau:
            self.ref, self.since = small, now
        return now - self.since


def _box(mask, rect_mm, px_per_mm):
    x0, y0, x1, y1 = (max(0, round(v * px_per_mm)) for v in rect_mm)
    mask[y0:y1, x0:x1] = True


def hand_in_view(norm, board, block_mask, px_per_mm=GATE_PX_PER_MM):
    """(hand?, largest blob in mm2) on a paper-normalized top-down board image. block_mask: the block's
    pixels (BlockPose.mask), ignored after growing by BLOCK_GROW_MM."""
    background = cv2.medianBlur(norm, round(BG_MM * px_per_mm) | 1)   # local paper colour
    not_paper = np.abs(norm.astype(np.int16) - background.astype(np.int16)).max(axis=2) > NOT_PAPER_DEV
    ignore = np.zeros_like(not_paper)
    for cx, cy in board.markers.values():
        s = board.marker_size_mm / 2 + MARKER_MARGIN_MM
        _box(ignore, (cx - s, cy - s, cx + s, cy + s), px_per_mm)
    g = 2 * round(BLOCK_GROW_MM * px_per_mm) + 1
    ignore |= cv2.dilate(block_mask.astype(np.uint8), np.ones((g, g), np.uint8)) > 0
    k = max(1, round(OPEN_MM * px_per_mm))
    opened = cv2.morphologyEx((not_paper & ~ignore).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    largest = float(stats[1:, cv2.CC_STAT_AREA].max()) / px_per_mm ** 2 if n > 1 else 0.0
    e = max(1, round(EDGE_MM * px_per_mm))
    for i in range(1, n):
        blob = labels == i
        width = 2 * float(cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 5).max()) / px_per_mm
        if width < THIN_MM:
            continue   # thin and elongated: a wire, never a hand
        area = stats[i, cv2.CC_STAT_AREA] / px_per_mm ** 2
        if area >= HAND_MIN_MM2 or _edge_width(blob, e) / px_per_mm >= EDGE_WIDTH_MM:
            return True, largest
    return False, largest


def _edge_width(blob, e):
    """px: the longest stretch of the image border (within e px of it) that the blob covers."""
    best = 0
    for strip, axis in ((blob[:e, :], 1), (blob[-e:, :], 1), (blob[:, :e], 0), (blob[:, -e:], 0)):
        hit = np.flatnonzero(strip.any(axis=1 - axis))
        if hit.size:
            best = max(best, int(hit.max() - hit.min() + 1))
    return best


# Apparent marker px per board mm the camera must give (Oct 30, from frames/, docs/PERF.md): zoomed-out frames
# read 1.95 and correctly zoomed ones 4.90, so the bar is their midpoint. The old bar (3.3) was on the
# edge-width-corrected value, which reads ~3.3 when the zoom is right: no headroom. ASSEMVIO_MIN_PX_PER_MM overrides.
MIN_PX_PER_MM = 3.425   # (1.95 + 4.90) / 2
MIN_PX_ENV = "ASSEMVIO_MIN_PX_PER_MM"
ZOOMED_OUT = "Camera zoomed out: fix zoom"


def _min_px_per_mm():
    try:
        return float(os.environ[MIN_PX_ENV])
    except (KeyError, ValueError):
        return MIN_PX_PER_MM


def marker_px_per_mm(gray, found, board, baseline_w=None):
    """Camera px per board mm from the markers' own size: mean side in px over marker_size_mm (apparent).
    With baseline_w (edge width at zoom 100, camera.json's edge_w_1x) it is scaled by baseline_w / w, the
    rig_report rho_eff: a digital zoom adds pixels without detail, and w grows with it. The gate does not use
    that correction; scripts/zoom_report.py prints both."""
    sides = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for c in found.values() for i in range(4)]
    rho = float(np.mean(sides)) / board.marker_size_mm
    if baseline_w:
        from assemvio.vision.rig import edge_width   # local: vision.rig pulls in the camera stack
        w, _ = edge_width(gray, found)
        if w:
            rho *= baseline_w / w
    return rho


class ViewGate:
    """Is this frame worth a shape check? Still for still_s, all markers visible, paper patch readable, the
    terminal block found, no hand. The cheap test runs first: the rest only once the view has settled."""

    def __init__(self, board, block=None, still_s=STILL_S, clock=time.monotonic, min_px_per_mm=None,
                 min_markers=None):
        self.board, self.block, self.still_s = board, block or Block.load(), still_s
        self.min_px_per_mm = _min_px_per_mm() if min_px_per_mm is None else min_px_per_mm
        self.min_markers = min_markers   # hardware.MIN_MARKERS; None = every marker
        self.stillness = Stillness(clock=clock)

    def reset(self):
        """Forget the view so far (the camera was gone): the still spell starts over with the next frame."""
        self.stillness.ref = self.stillness.since = None

    def assess(self, frame):
        """View with the readiness verdict. Markers and the block are looked for on every frame (the live view
        draws the hole labels from them); the hand check only runs once the view has settled."""
        still = self.stillness.update(frame)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        markers = {}
        n, H_board2img = find_board(gray, self.board, markers, self.min_markers)
        px = marker_px_per_mm(gray, markers, self.board) if H_board2img is not None else None
        zoomed_out = px is not None and px < self.min_px_per_mm
        norm = pose = why = gains = None
        if H_board2img is not None:
            norm, gains, why = normalize_paper(warp_board(frame, H_board2img, self.board, GATE_PX_PER_MM), GATE_PX_PER_MM)
            if norm is not None:
                pose = find_block(norm, GATE_PX_PER_MM, self.board, self.block)
        view = lambda ready, reason: View(ready, reason, H_board2img, pose, too_dim(gains), px, zoomed_out,
                                          n == len(self.board.markers))
        if zoomed_out:   # first: no wait will fix it, and every later check would be on too coarse a picture
            return view(False, ZOOMED_OUT)
        if still < self.still_s:
            return view(False, f"settling ({still:.1f} s still)")
        if H_board2img is None:
            return view(False, f"markers {n}/{len(self.board.markers)} visible")
        if norm is None:
            return view(False, why)
        if pose is None:
            return view(False, "terminal block not found")
        if not pose.ok:
            return view(False, "block ends not sure")
        hand, _ = hand_in_view(norm, self.board, pose.mask)
        if hand:
            return view(False, "hand in view")
        return view(True, "clear")


# ---------------------------------------------------------------- the step loop

def frame_id(frame):
    """sha256 of the frame's bytes, first 12 hex digits: names the frame a result came from."""
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()[:12]


def _without(look, parts):
    """look with every slot whose seen part is parts[slot] dropped from both witnesses."""
    def drop(o):
        return replace(o, occupied={s: v for s, v in o.occupied.items() if parts.get(s) != v.part})
    return replace(look, shape=drop(look.shape), colour=drop(look.colour))


def unsure_slots(reason):
    """The terminals an UNSURE, UNKNOWN or VERIFYING verdict names, in its order."""
    for prefix in (UNSURE_PREFIX, DISAGREE, "can't see:"):
        if reason.startswith(prefix):
            return [s for s in re.findall(r"\bT\d+\b", reason[len(prefix):].split("(")[0]) if s in hardware.TERMINALS]
    return []


def _named(look, slot):
    """The parts either check names at slot."""
    return {o.occupied[slot].part for o in (look.shape, look.colour) if slot in o.occupied}


def _taken(look, slots):
    """look with slots ({slot: Placement, or None for empty}) read as a lead said they are, in both checks."""
    def put(o):
        occupied = {s: v for s, v in o.occupied.items() if s not in slots}
        occupied.update({s: Seen(p.part, p.orientation_deg or 0.0, p.polarity_deg)
                         for s, p in slots.items() if p is not None})
        return replace(o, occupied=occupied, occluded=set(o.occluded) - set(slots),
                       scores={s: v for s, v in o.scores.items() if s not in slots})
    return replace(look, shape=put(look.shape), colour=put(look.colour))


# Observation fields that name terminals with a doubt of their own, on versions that check for them
DOUBTS = {"loose": "is not pushed in", "unknown": "holds a wire the camera doesn't know"}


def _doubts(look, slot):
    """What the shape check doubts about the wire at slot, beyond not reading it: a set of DOUBTS' words."""
    return {words for field, words in DOUBTS.items() if slot in (getattr(look.shape, field, None) or ())}


@dataclass(frozen=True)
class Approval:
    """A lead looked at one terminal the camera wasn't sure of and said it is right."""
    lead: str
    placement: object     # the Placement the plan wants there, None if it should be empty
    named: frozenset      # the parts the checks named there when it was approved
    step: int             # the step it was given in
    scene: object         # memory.Scene of the look the lead was shown: the approval is about this and nothing else
    doubts: frozenset     # what the camera already doubted there (DOUBTS), so the lead settled that too


class Mentor:
    """perceive(frame) -> crosscheck.Look: the shape check's Observation and the colour
    witness's on the same frame; speak(text) blocks;
    say(step, verdict) -> text; cue() starts a short sound without blocking, right before each shape check. The plan's steps run in order; done is True after the last one passes.

    jobs (assemvio/jobs.Worker, optional): the shape check, the model and speech run on its thread and frame() / ask() return
    at once; results are applied when the camera loop calls jobs.poll(). Without it, every call blocks.
    speech (another Worker, optional; P4b-2): speech gets its own lane, so words never wait behind a shape check.
    Without it, speech shares jobs' lane."""

    def __init__(self, plan, perceive, speak, say=say_instruction, cue=lambda: None, max_rechecks=MAX_RECHECKS,
                 make_verifier=CrossCheckVerifier, answer=None, clock=time.monotonic, jobs=None, speech=None,
                 vote=True, observe=lambda kind, **data: None):
        self.plan, self.perceive, self.speak, self.say, self.cue = plan, perceive, speak, say, cue
        self.jobs, self.pending = jobs, None   # pending: the shape check job in flight, if any
        self.speech = speech if speech is not None else jobs
        self.clock = clock
        self.max_rechecks, self.make_verifier = max_rechecks, make_verifier
        self.observe = observe   # told what happened, on the camera thread: see _tell
        self.vote, self.voting = vote, None   # voting: the Vote in progress after a disagreement, if any
        if answer is None:
            from .answer import answer
        self.answer = answer
        self._new_unit()
        self.rejected = None    # (lead, slots): a lead said the unsure terminals are wrong; until the next check
        self.done, self.status, self.last_look = False, "", None
        self.message = ""   # the last words said, drawn big on screen (mentor_demo.render)

    def _tell(self, kind, **data):
        """Tell the unit record and the worker screen what happened: plan(plan), check(step, verdict, look) for a
        verdict the worker hears, done(steps, how "camera" | "worker" | "lead", look, taken {slot: lead} the camera
        did not settle), lead(step, lead, right, slots, camera_said, look), lead_ended(step, slot, lead, why),
        wires(wires, look) after every verdict (memory.WireMemory), finished(). An observer that fails is logged;
        it never stops the build."""
        try:
            self.observe(kind, **data)
        except Exception:
            log.exception("observer failed on %s", kind)

    def _new_unit(self):
        self.approved = {}      # slot -> Approval, while it holds
        self.ended = {}         # slot -> (lead, why): an approval that stopped holding, until the hole is settled again
        self.memory = memory.WireMemory()
        self.judged = []        # the looks behind the last verdict, as the camera read them

    def _finish(self):
        self.done, self.status = True, "all steps done"
        self._out("All steps done.")
        self._tell("finished")

    def _out(self, text, instruction=False):
        """Say text. With a speech lane (P4b-3), lines still queued are never dropped: they and this one
        become one utterance, in order, each said once. The only line replaced is a queued instruction for
        an older step: that step is over, so its instruction is stale (and a queued "Checking.", once any
        other line follows it). A line already being said finishes, and a
        line identical to one being said right now is dropped (LX-4)."""
        if self.speech is None:
            self.message = text
            log_event("speak", self.step.id if hasattr(self, "k") else None, text=text)
            self.speak(text)
            return
        step_id = self.step.id
        now = self.speech.running("speak")
        if now is not None and text in (line for line, _, _ in now.data or ()):
            return   # already being said: saying it again right after would only repeat it
        lines = []
        for job in self.speech.take_queued("speak"):
            for line, was_instruction, sid in job.data:
                if was_instruction and sid != step_id:
                    continue
                if line == CHECKING_SAID and text != CHECKING_SAID:
                    continue   # PL-1: not said yet and the answer is here, so "Checking." is stale
                if line not in (seen[0] for seen in lines):
                    lines.append((line, was_instruction, sid))
        if text not in (seen[0] for seen in lines):
            lines.append((text, instruction, step_id))
        said = " ".join(seen[0] for seen in lines)
        self.message = said   # on screen at once: what the worker is about to hear
        log_event("speak", self.step.id if hasattr(self, "k") else None, text=text)
        # speak() mutes the mic itself (voice/mic_state), on whichever thread says it
        self.speech.submit("speak", lambda: self.speak(said), step_id=step_id, data=lines)

    @property
    def step(self):
        return self.plan.steps[self.k]

    def start(self):
        self._new_unit()
        self._tell("plan", plan=self.plan)
        self._begin(0)

    def load_plan(self, plan, said="Using the learned plan."):
        """Run this plan from step 1 now (a plan just learned): no restart. A shape check or the model job still in flight
        belonged to the old plan's step and is cancelled, so its answer can never land on a new step with the
        same id. Camera loop thread only, like every other change of the mentor's state."""
        if self.jobs is not None:
            self.jobs.cancel_kinds(("shape", "answer"))
        self.pending, self.plan, self.done, self.last_look = None, plan, False, None
        self._new_unit()
        self._out(said)
        self._tell("plan", plan=plan)
        self._begin(0)

    def _ahead(self, look, v):
        """The worker built ahead of the plan. Code decides, on this same look, with each later step's own
        verifier: if step j's cumulative E_j passes, steps k..j are all done ("Steps 1 and 2 done.") and the
        mentor moves past j. Else, if every error is an unexpected part that is exactly some later steps'
        placements, those steps are done early and step k is still the one to do. Returns True if it spoke."""
        steps = self.plan.steps
        # Never jump over a step only the worker can confirm (verification "human"): stop just before it.
        stop = next((i for i in range(self.k + 1, len(steps)) if steps[i].verification == "human"), len(steps))
        # Parts already placed for steps past that stop are not errors in E_j; leave them out of the jump check,
        # or one built-ahead part beyond the confirm step would block the jump up to it.
        beyond = {s: p.part for st in steps[stop:] for s, p in st.place.items()}
        near = _without(look, beyond)
        for j in range(stop - 1, self.k, -1):
            if self.make_verifier(self.plan, j).update(near).state == "PASS":
                first, last = steps[self.k].id, steps[j].id
                self._out(f"Steps {first} and {last} done." if j == self.k + 1 else f"Steps {first} to {last} done.")
                self._remember(j)
                self._passed(steps[self.k:j + 1], look)
                if j + 1 < len(steps):
                    self._begin(j + 1)
                else:
                    self._finish()
                return True
        if not v.errors or any(e["kind"] != "unexpected" for e in v.errors):
            return False
        extra = {e["slot"]: e["observed"] for e in v.errors}
        early = [st for st in steps[self.k + 1:]
                 if st.verification != "human" and st.place and all(extra.get(s) == p.part for s, p in st.place.items())]
        if {s for st in early for s in st.place} != set(extra):
            return False   # some extra part belongs to no later step: a real mistake, _fix says it
        ids = [str(st.id) for st in early]
        done = f"Step {ids[0]}" if len(ids) == 1 else f"Steps {', '.join(ids[:-1])} and {ids[-1]}"
        if not v.missing:   # step k itself is right; only a confirm step kept the jump from reaching the rest
            self._out(f"Step {self.step.id} done. {done} done early.")
            self._passed([self.step], look)
            self._begin(self.k + 1)
            return True
        now = self.say(self.step)
        self._out(f"{done} done early. Now {now[:1].lower()}{now[1:]}")
        return True

    def _confirm(self):
        """Key c: the worker says they did a step the camera can't check. Advances exactly one step."""
        if self.step.verification != "human":
            self._out("This step is checked by the camera.")
            return
        self._out(f"Step {self.step.id} confirmed.")
        self._tell("done", steps=[self.step], how="worker", look=None, taken={})
        if self.k + 1 < len(self.plan.steps):
            self._begin(self.k + 1)
        else:
            self._finish()

    def _begin(self, k):
        self.k, self.verifier = k, self.make_verifier(self.plan, k)
        self.rechecks, self.wanted, self.last, self.voting, self.rejected = 0, False, None, None, None
        key = "c" if self.step.verification == "human" else "n"
        self.status = f"step {self.step.id}/{len(self.plan.steps)}: press {key} when done"
        self._out(self.say(self.step), instruction=True)

    def key(self, ch):
        if self.done:
            return
        log_event("key", self.step.id, key=ch)
        if ch == "c":
            self._confirm()
        elif ch == "n" and self.step.verification == "human":
            self._out("Press c when you have done it.")   # only the worker can confirm it; no camera call
        elif ch == "n":
            self.wanted, self.rechecks, self.rejected = True, 0, None
            self.status = f"step {self.step.id}: waiting for a clear view"
            self._out(CHECKING_SAID)
            self.message = CHECKING_SHOWN   # until the verdict's words (or Esc) replace it
        elif ch == "r":
            # Repeat what matters now: the problem if the last check found one, else the instruction.
            self._out(self.say(self.step, self.last if self.last and self.last.state in PROBLEMS else None))

    def ask(self, question):
        """ANSWER mode: the model explains the last look and verdict for this step; nothing it says changes them.
        Speaks and returns the guarded answer."""
        expected = {s: p.part for s, p in self.plan.expected_after(self.k).items()}
        context = build_context(self.step, expected, self.last_look, self.last)
        crop = self.last_look.crop if self.last_look else None
        if self.jobs is not None:   # the model on the worker; the answer is spoken when the loop polls
            self.jobs.submit("answer", lambda: self.answer(question, context, crop=crop), step_id=self.step.id,
                             on_done=lambda job: self._answered(question, job))
            return None
        text = self.answer(question, context, crop=crop)
        log.info("Q: %s -> A: %s", question, text)
        self._out(text)
        return text

    def _answered(self, question, job):
        text = job.result if job.error is None else NOT_SURE
        log.info("Q: %s -> A: %s", question, text)
        self._out(text)

    def frame(self, frame, view):
        """Run a check if one is wanted and the view allows it. Returns the Verdict, or None."""
        if not self.done and self.wanted and getattr(view, "zoomed_out", False):
            # Refused, not postponed: no wait fixes the zoom, and a check queued now would fire on the first
            # frame after it, unasked. The worker fixes it and presses n again.
            self.wanted = False
            self.status = f"step {self.step.id}: {view.reason}"
            self._out(view.reason)
            return None
        if self.voting is not None and not self.done:
            return self._vote_frame(frame, view)
        if self.done or not self.wanted or not view.ready or self.step.verification == "human":
            return None
        if self.pending is not None and self.pending.polled:
            self.pending = None   # the worker's poll dropped it (stale step); free to look again
        if self.pending is not None:
            return None   # one shape check job at a time; this frame is only shown
        self.wanted = False
        return self._look(frame)

    def _look(self, frame, **logged):
        """One full check of this frame (the shape check + colour), on the jobs lane if there is one. Returns the Verdict
        when it ran here, else None (the poll applies it)."""
        stamp = {"step_id": self.step.id, "frame_id": frame_id(frame), "t_monotonic": self.clock()}
        self.cue()   # returns at once; the tick plays while the shape check runs
        log_event("check", self.step.id, frame_id=stamp["frame_id"], **logged)
        if self.jobs is not None:
            frame = frame.copy()   # the camera may reuse its buffer while the worker reads this one
            self.status = f"step {self.step.id}: checking"
            self.pending = self.jobs.submit("shape", lambda: self.perceive(frame), step_id=stamp["step_id"],
                                            frame_id=stamp["frame_id"], on_done=lambda job: self._looked(job, stamp))
            return None
        try:
            look = self.perceive(frame)
        except Exception as e:
            return self._check_failed(e)
        return self._stamped(look, stamp)

    def cancel(self):
        """Esc during a job, or while an n press still waits for a clear view: shape check and any model
        answer in flight are cancelled and their results discarded, and "Checking…" leaves the screen. Press n
        to check again. True if anything was cancelled."""
        hit = self.jobs.cancel_kinds(("shape", "answer")) if self.jobs is not None else []
        waiting = self.wanted or self.voting is not None
        self.voting = None
        self.pending = None
        if hit or waiting:
            self.wanted = False
            self.status = f"step {self.step.id}: check cancelled, press n"
            if self.message == CHECKING_SHOWN:
                self.message = ""
            log.info("cancelled jobs %s%s", hit, " (and a check waiting for a clear view)" if waiting else "")
        return bool(hit) or waiting

    def camera_lost(self):
        """The camera stopped. Any check asked for or running is dropped: the board can change unseen before the
        camera is back, so nothing seen before the gap may settle a step after it."""
        if self.jobs is not None:
            self.jobs.cancel_kinds(("shape",))
        self.wanted, self.voting, self.pending = False, None, None
        self.last, self.rejected = None, None
        for s in list(self.approved):   # a lead's word is about wires seen before the gap
            self._end_approval(s, "the camera was gone for a while")
        self.memory.disturbed("the camera was gone", self.step.id)
        if not self.done:
            self.status = f"step {self.step.id}: camera lost, reconnecting"
        self._out(CAMERA_LOST_SAID)

    def camera_back(self):
        if self.done:
            self._out("Camera is back.")
            return
        key, what = ("c", "when you have done it") if self.step.verification == "human" else ("n", "to check")
        self.status = f"step {self.step.id}/{len(self.plan.steps)}: press {key} when done"
        self._out(f"Camera is back. Press {key} {what}.")

    def _looked(self, job, stamp):
        """on_done for a shape job, on the camera loop's thread."""
        if job is self.pending:
            self.pending = None
        if job.error is not None:
            return self._check_failed(job.error)
        return self._stamped(job.result, stamp)

    def _stamped(self, look, stamp):
        # perceive may stamp its own result (an async pipeline); fill in only what it left out
        return self.apply(replace(look, **{k: v for k, v in stamp.items() if getattr(look, k) is None}))

    def _check_failed(self, e):
        """Why a look failed, said and logged; the demo carries on. Returns None (in a vote, the UNSURE it
        ends with: a refused or failed look is never a vote for PASS)."""
        if self.voting is not None:
            return self._vote_end("out of API calls" if isinstance(e, BudgetExceeded) else "a look failed")
        if isinstance(e, BlockUnsure):
            log.info("check refused: %s", e)
            self.status = "block ends not sure"
            self._out("Not sure where the holes are.")
            return None
        if isinstance(e, BudgetExceeded):
            log.info("check refused: %s", e)
            self.status = "out of API calls for today"
            self._out("I can't check: today's API calls are used up.")
            return None
        # any other error: a demo must not die on one bad frame; the log says what happened
        log.info("check failed: %s: %s", type(e).__name__, e)
        self.status = "check failed"
        self._out("I couldn't check that. Press n to try again.")
        return None

    def apply(self, look):
        """Use one inspection result. Only a result for the current step counts; any other (or an unstamped
        one) is logged as stale and changes nothing. Returns the Verdict, or None."""
        if self.done or look.step_id != self.step.id:
            log.info("stale result ignored: step %s, frame %s, t %s (now step %s)",
                     look.step_id, look.frame_id, look.t_monotonic, self.step.id)
            return None
        self.last_look = look   # as the camera read it, for the screen and the model
        if self.voting is not None:
            return self._vote_look(look)
        self.judged, look = [look], self._with_approved(look)
        v = self.last = (self.verifier.update(look, recheck=True) if self.rechecks
                         else self.verifier.update(look))
        return self._settle(look, v)

    # ------------------------------------------------------------ a lead's word on a "not sure"

    def unsure(self):
        """{slot: Placement or None} a lead may settle now: the terminals the last check wasn't sure of, with what
        the plan wants in each. Empty when there is nothing to settle: no such verdict, a lead already said wrong, a
        check wanted or running, or something moved during it (then only a fresh check counts)."""
        v = self.last
        if (self.done or v is None or v.state not in ("UNSURE", "UNKNOWN", "VERIFYING") or SCENE_CHANGED in v.reason
                or self.rejected or self.last_look is None or self.wanted or self.pending is not None
                or self.voting is not None or not hasattr(self.verifier, "slot_results")):
            return {}
        slots = unsure_slots(v.reason)
        states = self.verifier.slot_results(self._with_approved(self.last_look))
        slots += [s for s, (state, _) in states.items() if state in ("UNSURE", "UNKNOWN") and s not in slots]
        expected = self.plan.expected_after(self.k)
        return {s: expected.get(s) for s in slots}

    def approve(self, lead, verdict):
        """The lead has looked: every terminal in unsure() is as the plan wants it. verdict: the one they were
        shown; if anything happened since, nothing is approved and this returns False. Nothing passes here: a fresh
        look follows, and the approval counts in it only if those terminals still look as they did. The rest of the
        board is judged on that fresh look, so a mistake made meanwhile is still a mistake."""
        slots = self.unsure()
        if not slots or verdict is not self.last:
            return False
        for s, p in slots.items():
            self.approved[s] = Approval(lead, p, frozenset(_named(self.last_look, s)), self.step.id,
                                        self.last_look.scene, frozenset(_doubts(self.last_look, s)))
            self.ended.pop(s, None)
        log_event("override", self.step.id, right=True, terminals=list(slots), camera=verdict.reason)
        self._tell("lead", step=self.step, lead=lead, right=True, slots=slots, camera_said=verdict.reason,
                   look=self.last_look)
        self.verifier = self.make_verifier(self.plan, self.k)
        self.wanted, self.rechecks = True, 0
        self.status = f"step {self.step.id}: a lead approved, looking again"
        self._out(CHECKING_SAID)
        self.message = CHECKING_SHOWN
        return True

    def reject(self, lead, verdict):
        """The lead has looked and it is wrong: the worker fixes it and checks again. False as for approve."""
        slots = self.unsure()
        if not slots or verdict is not self.last:
            return False
        self.rejected = (lead, tuple(slots))
        log_event("override", self.step.id, right=False, terminals=list(slots), camera=verdict.reason)
        self._tell("lead", step=self.step, lead=lead, right=False, slots=slots, camera_said=verdict.reason,
                   look=self.last_look)
        self._out("Fix it, then press n.")
        return True

    def _with_approved(self, look):
        """look, with each approved terminal the camera still can't settle read as the lead said. An approval ends for
        good once the plan wants something else there, both checks agree the terminal is wrong or empty, either
        check names a part it didn't then, the camera has a new doubt about the wire (DOUBTS), or the hole no
        longer looks as it did (or there is no picture to tell by): the camera's word counts again."""
        if not self.approved:
            return look
        expected, states = self.plan.expected_after(self.k), self.verifier.slot_results(look)
        slots = {}
        for s, a in list(self.approved.items()):
            state = states.get(s, ("PASS",))[0]
            known = a.named | {"wire"} | ({a.placement.part} if a.placement else set())
            new, doubts = _named(look, s) - known, sorted(_doubts(look, s) - a.doubts)
            why = ("the plan wants something else there" if expected.get(s) != a.placement else
                   f"{_terminal(s)} is empty" if state == "INCOMPLETE" else
                   f"{_terminal(s)} is wrong" if state == "FAIL" else
                   f"{_terminal(s)} now reads as {', '.join(sorted(new))}" if new else
                   f"{_terminal(s)} {doubts[0]}" if doubts else
                   "there is no picture to compare" if a.scene is None or look.scene is None else
                   f"{_terminal(s)} looks different" if memory.changed(a.scene, look.scene, s) else None)
            if why:
                self._end_approval(s, why)
            elif state != "PASS":
                slots[s] = a.placement
        return _taken(look, slots) if slots else look

    def _end_approval(self, slot, why):
        """It stops counting; the unit's record keeps that it was given, and when and why it ended."""
        a = self.approved.pop(slot)
        self.ended[slot] = (a.lead, why)
        log_event("override", self.step.id, ended=why, terminals=[slot])
        log.info("lead's approval of %s ended: %s", slot, why)
        if not self.done:
            self._tell("lead_ended", step=self.step, slot=slot, lead=a.lead, why=why)

    def _leads(self):
        """{slot: lead} for the approved terminals the camera did not settle itself in every look behind the verdict."""
        if not self.approved:
            return {}
        states = [self.verifier.slot_results(look) for look in self.judged]
        return {s: a.lead for s, a in self.approved.items()
                if any(r.get(s, ("PASS",))[0] != "PASS" for r in states)}

    def _by_lead(self, steps):
        """True if these steps rest on an approval given in one of them; an older one is only noted beside the step."""
        return any(self.approved[s].step in [st.id for st in steps] for s in self._leads())

    def _passed(self, steps, look):
        self._tell("done", steps=steps, how="lead" if self._by_lead(steps) else "camera", look=look,
                   taken=self._leads())

    def _remember(self, k):
        """Note what the looks behind this verdict showed at every wire up to step k (memory.py). It changes no verdict."""
        verifier = self.verifier if k == self.k else self.make_verifier(self.plan, k)
        if not self.judged or not hasattr(verifier, "slot_results"):
            return
        per, states = [verifier.slot_results(look) for look in self.judged], {}
        expected = {s: p.part for s, p in self.plan.expected_after(k).items()}
        for s in expected:   # more than half the looks, as the vote counts them
            seen = [r[s][0] for r in per if s in r]
            states[s] = next((st for st in seen if seen.count(st) * 2 > len(per)), "UNSURE")
        if SCENE_CHANGED in self.last.reason:
            states = {}   # the looks are of different scenes: none of them settles anything
        self.memory.update(expected, states, self.judged[-1].scene, self.step.id, self._leads())
        for s in [s for s, st in states.items() if st == "PASS"]:
            self.ended.pop(s, None)
        self._tell("wires", wires=self.memory.wires, look=self.judged[-1])

    def _settle(self, look, v):
        """Log, say and act on the verdict for this step's look (look: with any lead's word in it). A pass that rests
        on a lead is not logged as a camera verdict. Returns v."""
        self._remember(self.k)
        shape = {s: o.part for s, o in look.shape.occupied.items()}
        colour = {s: o.part for s, o in look.colour.occupied.items()}
        log.info("step %d check: %s (%s) shape %s colour %s", self.step.id, v.state, v.reason, shape, colour)
        if v.state != "PASS" or not self._by_lead([self.step]):
            log_event("verdict", self.step.id, state=v.state, reason=v.reason, errors=v.errors, missing=v.missing)
        self.status = f"step {self.step.id}: {v.state} ({v.reason})"
        if v.state in ("FAIL", "INCOMPLETE") and self._ahead(look, v):
            return v
        if v.state == "PASS":
            self._out(self.say(self.step, v))
            self._tell("check", step=self.step, verdict=v, look=look)
            self._passed([self.step], look)
            if self.k + 1 < len(self.plan.steps):
                self._begin(self.k + 1)
            else:
                self._finish()
        elif v.state == "VERIFYING" and self._can_vote():
            self._start_vote(look, v)
        elif v.state == "VERIFYING" and self.rechecks < self.max_rechecks:
            self.rechecks += 1
            self.wanted = True   # look again at the next clear frame, without being asked
        else:
            self._out(self.say(self.step, v))
            self._tell("check", step=self.step, verdict=v, look=look)
        return v

    # ------------------------------------------------------------ the vote

    def _can_vote(self):
        return self.vote and hasattr(self.verifier, "vote")

    def _start_vote(self, look, v):
        """shape and colour disagreed: instead of one more look, three fresh ones (see _vote_frame)."""
        split = v.reason[len(DISAGREE):].strip() if v.reason.startswith(DISAGREE) else ""
        self.voting = Vote(self.clock(), look.t_monotonic, split=split, first=look)
        self.status = f"step {self.step.id}: checking again"
        self._out(AGAIN_SAID)
        self.message = AGAIN_SHOWN   # until the vote's words replace it

    def _vote_frame(self, frame, view):
        """Take the next fresh frame of the vote when the view is clear and the gap since the last capture is
        enough; time spent waiting for a clear view is added up, and past VOTE_WAIT_S the vote ends UNSURE."""
        vote, now = self.voting, self.clock()
        waited, vote.tick = now - vote.tick, now
        if self.pending is not None and self.pending.polled:
            self.pending = None
        if self.pending is not None or vote.captured >= VOTE_FRAMES:
            return None   # a look is in flight: nothing to wait for or capture
        clear = view.ready and not getattr(view, "zoomed_out", False)
        if not clear:
            vote.waited += waited
            return self._vote_end(f"no clear view in {VOTE_WAIT_S:g} s") if vote.waited >= VOTE_WAIT_S else None
        if now - vote.last_capture < VOTE_GAP_S:
            return None
        vote.captured, vote.last_capture = vote.captured + 1, now
        return self._look(frame, vote_frame=vote.captured)

    def _vote_look(self, look):
        vote = self.voting
        vote.looks.append(look)
        results = {s: r[0] for s, r in self.verifier.slot_results(self._with_approved(look)).items()}
        log_event("vote", self.step.id, frame=len(vote.looks), frame_id=look.frame_id, results=results)
        if len(vote.looks) < VOTE_FRAMES:
            return None
        self.voting = None
        # An approval that ended in any of these looks counts in none of them, so it is applied only now.
        self.judged, looks = vote.looks, [self._with_approved(seen) for seen in vote.looks]
        look = looks[-1]
        v, tally = self.verifier.vote(looks, before=vote.first)
        log_event("vote", self.step.id, tally=tally, state=v.state, reason=v.reason)
        log.info("step %d vote: %s", self.step.id, "; ".join(tally))
        self.last = v
        return self._settle(look, v)

    def _vote_end(self, why):
        """The vote can't finish (no clear view, budget refused, a look failed): UNSURE on the terminals that
        disagreed, never a pass."""
        vote, self.voting = self.voting, None
        v = Verdict("UNSURE", reason=f"{UNSURE_PREFIX} {vote.split or '?'} ({why}; {len(vote.looks)} of "
                                     f"{VOTE_FRAMES} looks)",
                    expected={s: e.part for s, e in self.verifier.expected.items()})
        log_event("vote", self.step.id, tally=[], state=v.state, why=why)
        self.last, self.judged = v, [self.last_look]
        return self._settle(self.last_look, v)
