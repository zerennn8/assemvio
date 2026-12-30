"""The terminal block's pose from its color, so it can move on the paper; wires are assigned to its holes.

Each look (no shape check): HSV threshold for the block's green on the paper-normalized board -> small close
(the darker mounting ears drop out without it) -> largest blob -> cv2.minAreaRect. From the rectangle:
  u   unit long axis, pointing from hole 1 toward hole N; hole 1 is the end nearer marker 0 (builder, Oct 29)
  n   unit normal out of the front face, n = (-u_y, u_x) (y grows downward), the side the wires come from
  p0  the front corner of the block's full-depth BODY at the hole-1 end

Ends (builder, Oct 29). The mask's own ends move: at the hole-1 end it keeps 0-5.5 mm of a darker,
partial-depth end piece or loses it to a long shadow, and at the far end it always has a narrow latch tab.
On Oct 29 after the block moved, the mask came out 49-51 mm instead of 53 and every wire read one hole
toward T1. The full-depth body (columns at least full_depth_frac of the block's depth) measured 42.5-44 mm
in every frame, so its ends are used, against the stored body length L:
  both body ends within end_tol_mm of L          -> p0 from both (averaged)
  else, latch length within latch_tol_mm of latch_mm -> the far end is good: p0 = far body end - L u
  else                                           -> "not sure" (ok False): no way to tell which end is right
Hole i's center is p0 + (hole1_mm + (i - 1) * pitch_mm) * u. A wire end goes to the hole nearest it along u
(within half a pitch), if it is at most reach_mm in front of the front edge. Paper columns play no part.

Why: on Oct 28 the block turned -8.9 deg and slid while a wire went in; the fixed paper columns read
T2/T3 as T3/T4 and the step failed with the wires right.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import hardware

BLOCK_CONFIG = hardware.TERMINAL_BLOCK_JSON   # one file for the hole count and the geometry


class BlockUnsure(Exception):
    """The block was found, but neither body end held up against L: which hole is which is not known."""


@dataclass(frozen=True)
class Block:
    pitch_mm: float      # hole to hole
    hole1_mm: float      # p0 to hole 1's center, along u
    holes: int
    hsv_lo: tuple        # OpenCV HSV (H 0..179)
    hsv_hi: tuple
    close_mm: float
    min_area_mm2: float  # blob area accepted as the block
    max_area_mm2: float
    body_length_mm: float  # L: full-depth body, no end piece, no latch
    latch_mm: float        # the latch tab past the body's far end
    latch_tol_mm: float
    end_tol_mm: float      # body ends this far from L are suspect
    full_depth_frac: float
    block_depth_mm: float  # front face to back face; a wire end behind the face by up to this is still on the block
    # Which way the row of holes runs. "long": along the block's long side, hole 1 nearer marker 0. "sheet": a small
    # connector can be deeper than it is wide, so take the side closest to the sheet's x axis (wires toward +y).
    holes_along: str = "long"

    @classmethod
    def load(cls, path=BLOCK_CONFIG):
        d = json.loads(Path(path).read_text())
        return cls(float(d["pitch_mm"]), float(d["hole1_mm"]), int(d["holes"]), tuple(d["hsv_lo"]),
                   tuple(d["hsv_hi"]), float(d["close_mm"]), float(d["area_mm2"][0]), float(d["area_mm2"][1]),
                   float(d["body_length_mm"]), float(d["latch_mm"]), float(d["latch_tol_mm"]),
                   float(d["end_tol_mm"]), float(d["full_depth_frac"]), float(d["block_depth_mm"]),
                   d.get("holes_along", "long"))


@dataclass
class BlockPose:
    p0: np.ndarray        # board mm
    u: np.ndarray
    n: np.ndarray
    length_mm: float
    depth_mm: float
    angle_deg: float      # of u, in board coordinates
    mask: np.ndarray      # the block's pixels in the image it was found in (bool), or None
    anchor: str = "both ends"   # which body end p0 came from, for the log; "not sure" when neither held up
    ok: bool = True

    def hole_center(self, i, block):
        return self.p0 + (block.hole1_mm + (i - 1) * block.pitch_mm) * self.u

    def __str__(self):
        head = f"block p0 ({self.p0[0]:.1f}, {self.p0[1]:.1f}) mm, angle {self.angle_deg:.1f} deg"
        if not self.ok:
            return f"{head}, ends not sure ({self.anchor_detail})"
        return f"{head}, body {self.length_mm:.1f} mm, anchored on {self.anchor}"

    anchor_detail: str = ""


def find_block(norm, px_per_mm, board, block):
    """BlockPose of the largest block-colored blob in a paper-normalized board image, or None if there is no
    blob of the block's size."""
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(block.hsv_lo, np.uint8), np.array(block.hsv_hi, np.uint8))
    k = max(1, round(block.close_mm * px_per_mm))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area_mm2 = stats[best, cv2.CC_STAT_AREA] / px_per_mm ** 2
    if not block.min_area_mm2 <= area_mm2 <= block.max_area_mm2:
        return None
    blob = labels == best
    ys, xs = np.nonzero(blob)
    pts = (np.column_stack([xs, ys]).astype(np.float32) + 0.5) / px_per_mm
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    length, depth = max(w, h), min(w, h)
    a = np.radians(a if w >= h else a + 90)
    u = np.array([np.cos(a), np.sin(a)])
    c = np.array([cx, cy])
    marker0 = np.array(board.markers[0], float)
    if block.holes_along == "sheet":
        if abs(u[0]) < abs(u[1]):   # the long side is the depth: turn to the other side
            u, length, depth = np.array([-u[1], u[0]]), depth, length
        u = u if u[0] > 0 else -u
    elif np.linalg.norm(c - length / 2 * u - marker0) > np.linalg.norm(c + length / 2 * u - marker0):
        u = -u   # hole 1 is the end nearer marker 0
    n = np.array([-u[1], u[0]])
    e0 = c - length / 2 * u                 # the mask's hole-1 end, on the center line
    along, across = (pts - e0) @ u, (pts - c) @ n
    near, far, latch = _body_ends(along, across, length, px_per_mm, block.full_depth_frac)
    L = block.body_length_mm
    off = (far - near) - L
    if abs(off) <= block.end_tol_mm:
        s0, anchor, ok = (near + far - L) / 2, "both ends", True
    elif abs(latch - block.latch_mm) <= block.latch_tol_mm:
        s0, anchor, ok = far - L, f"far end (hole-1 end off by {off:+.1f} mm)", True
    else:
        s0, anchor, ok = near, "not sure", False
    p0 = e0 + s0 * u + depth / 2 * n
    detail = f"body measured {far - near:.1f} mm vs {L:.1f}, latch {latch:.1f} mm vs {block.latch_mm:.1f}"
    return BlockPose(p0, u, n, L, float(depth), float(np.degrees(np.arctan2(u[1], u[0]))), blob, anchor, ok,
                     detail)


def _body_ends(along, across, length, px_per_mm, frac):
    """(near, far, latch) in mm along u from the mask's hole-1 end: the full-depth body's two ends, and how far
    the mask runs past the body's far end (the latch tab). Depth per 0.5 mm slice (one pixel at low res)."""
    w = max(0.5, 1.0 / px_per_mm)
    edges = np.arange(0.0, length + w, w)
    idx = np.clip((along / w).astype(int), 0, len(edges) - 1)
    lo = np.full(len(edges), np.inf)
    hi = np.full(len(edges), -np.inf)
    np.minimum.at(lo, idx, across)
    np.maximum.at(hi, idx, across)
    depth = np.where(np.isfinite(lo), hi - lo, 0.0)
    full = np.median(depth[depth > 0])
    body = np.flatnonzero(depth >= frac * full)
    half_px = 0.5 / px_per_mm   # pixel centers -> pixel edges
    near = float(along[idx == body[0]].min()) - half_px
    far = float(along[idx == body[-1]].max()) + half_px
    return near, far, float(along.max() + half_px - far)


# Endpoint gate (P2-7): how far BEHIND the front face a wire end may still count is block.block_depth_mm (the
# block's own depth, config/terminal_block.json): an end deeper than the block is past its back, not in a hole.
# A fixed -2 mm was too tight: a mask end 2.6 mm behind the face is the hole's end, not a stray. The front
# limit is reach_mm (15.0 mm in use).


def assign(end_mm, pose, block, reach_mm):
    """(slot or None, along_mm, front_mm) for one wire end in board mm. along_mm: from p0 along u. front_mm:
    how far in front of the front edge (0 if on or behind it). slot is "T<i>" for the nearest hole along u,
    or None unless all hold: the signed normal distance from the face is in [-block_depth_mm, reach_mm],
    along_mm is in [0, body_length_mm + latch_mm], and that hole is within half a pitch."""
    d = np.asarray(end_mm, float) - pose.p0
    along, normal = float(d @ pose.u), float(d @ pose.n)
    front = max(0.0, normal)
    i = int(np.clip(round((along - block.hole1_mm) / block.pitch_mm) + 1, 1, len(hardware.TERMINALS)))
    off = abs(along - (block.hole1_mm + (i - 1) * block.pitch_mm))
    gate = -block.block_depth_mm <= normal <= reach_mm and 0.0 <= along <= block.body_length_mm + block.latch_mm
    slot = hardware.TERMINALS[i - 1] if gate and off <= block.pitch_mm / 2 else None
    return slot, along, front
