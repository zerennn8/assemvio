"""Check loop: gate -> segment -> observe -> verify, with forced rechecks so a still scene can settle.

Why rechecks: the verifier needs several looks (two flags for FAIL, pass_frames clean checks for PASS),
but the change gate only fires when the picture changes. On a still bench it sends one frame and goes
quiet, so the verdict would sit in VERIFYING forever. While the state is still undecided (VERIFYING or
INCOMPLETE) we bypass the gate every recheck_s seconds, at most max_rechecks times per step, which
bounds what one step can cost in API calls.
"""
import time
from typing import Protocol

import cv2

from .observe import observe

RECHECK_STATES = {"VERIFYING", "INCOMPLETE"}


class Segmenter(Protocol):
    def segment(self, frame) -> list: ...   # list of observe.Detection


class CheckLoop:
    def __init__(self, gate, segmenter, verifier, board, H_img2board, clock=time.monotonic,
                 recheck_s=1.0, max_rechecks=5):
        self.gate, self.segmenter, self.board, self.H_img2board = gate, segmenter, board, H_img2board
        self.clock, self.recheck_s, self.max_rechecks = clock, recheck_s, max_rechecks
        self.set_step(verifier)

    def set_step(self, verifier):
        """Start a new step: fresh verifier, fresh recheck budget, and look once right away."""
        self.verifier, self.rechecks, self.last = verifier, 0, None
        self.last_check, self.pending = None, True

    def _due(self):
        return (self.last is not None and self.last.state in RECHECK_STATES
                and self.rechecks < self.max_rechecks
                and self.clock() - self.last_check >= self.recheck_s)

    def tick(self, frame):
        """Feed one camera frame. Returns a Verdict when a check ran, else None."""
        changed = self.gate.changed(frame)   # always call, so the gate's reference stays current
        if changed or self.pending:
            self.pending = False
        elif self._due():
            self.rechecks += 1
        else:
            return None
        return self.check(frame)

    def check(self, frame):
        obs = observe(self.segmenter.segment(frame), self.H_img2board, self.board)
        self.last = self.verifier.update(obs, crop_for=lambda slot: self.crop(frame, slot))
        self.last_check = self.clock()
        return self.last

    def crop(self, frame, slot):
        """The slot's rectangle, cut from the frame after warping it to board mm (what the judge sees)."""
        if slot not in self.board.slots:   # a terminal the plan allows but this board has no rectangle for
            return None
        flat = cv2.warpPerspective(frame, self.H_img2board, (self.board.width_mm, self.board.height_mm))
        x0, y0, x1, y1 = (int(round(v)) for v in self.board.slots[slot])
        return flat[y0:y1, x0:x1]
