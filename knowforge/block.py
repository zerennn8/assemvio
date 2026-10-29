"""The terminal block's pose from its color, so it can move on the paper; wires are assigned to its holes.

Each look (no SAM call): HSV threshold for the block's green on the paper-normalized board -> small close
(the darker mounting ears drop out without it) -> largest blob -> cv2.minAreaRect. From the rectangle:
  u   unit long axis, pointing from hole 1 toward hole N; hole 1 is the end nearer marker 0 (builder, Oct 29)
  n   unit normal out of the front face, n = (-u_y, u_x) (y grows downward), the side the wires come from
  p0  the rectangle's front corner at the hole-1 end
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

ROOT = Path(__file__).resolve().parent.parent
BLOCK_CONFIG = ROOT / "config" / "terminal_block.json"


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

    @classmethod
    def load(cls, path=BLOCK_CONFIG):
        d = json.loads(Path(path).read_text())
        return cls(float(d["pitch_mm"]), float(d["hole1_mm"]), int(d["holes"]), tuple(d["hsv_lo"]),
                   tuple(d["hsv_hi"]), float(d["close_mm"]), float(d["area_mm2"][0]), float(d["area_mm2"][1]))


@dataclass
class BlockPose:
    p0: np.ndarray        # board mm
    u: np.ndarray
    n: np.ndarray
    length_mm: float
    depth_mm: float
    angle_deg: float      # of u, in board coordinates
    mask: np.ndarray      # the block's pixels in the image it was found in (bool), or None

    def hole_center(self, i, block):
        return self.p0 + (block.hole1_mm + (i - 1) * block.pitch_mm) * self.u

    def __str__(self):
        return (f"block p0 ({self.p0[0]:.1f}, {self.p0[1]:.1f}) mm, angle {self.angle_deg:.1f} deg, "
                f"{self.length_mm:.1f} x {self.depth_mm:.1f} mm")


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
    if np.linalg.norm(c - length / 2 * u - marker0) > np.linalg.norm(c + length / 2 * u - marker0):
        u = -u   # hole 1 is the end nearer marker 0
    n = np.array([-u[1], u[0]])
    p0 = c - length / 2 * u + depth / 2 * n
    return BlockPose(p0, u, n, float(length), float(depth), float(np.degrees(np.arctan2(u[1], u[0]))), blob)


def assign(end_mm, pose, block, reach_mm):
    """(slot or None, along_mm, front_mm) for one wire end in board mm. along_mm: from p0 along u. front_mm:
    how far in front of the front edge (0 if on or behind it). slot is "T<i>" for the nearest hole along u,
    None if that hole is more than half a pitch away (past an end of the block) or front_mm > reach_mm."""
    d = np.asarray(end_mm, float) - pose.p0
    along, front = float(d @ pose.u), max(0.0, float(d @ pose.n))
    i = int(np.clip(round((along - block.hole1_mm) / block.pitch_mm) + 1, 1, block.holes))
    off = abs(along - (block.hole1_mm + (i - 1) * block.pitch_mm))
    slot = f"T{i}" if off <= block.pitch_mm / 2 and front <= reach_mm else None
    return slot, along, front
