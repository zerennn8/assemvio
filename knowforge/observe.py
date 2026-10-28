"""Segmentation masks -> what is in each slot (the observed set O), in board coordinates."""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Detection:          # one mask from the segmenter (SAM 3.1)
    label: str            # the text prompt that found it, e.g. "red wire" or "hand"
    mask: np.ndarray      # bool, same size as the camera frame
    score: float


@dataclass
class Seen:
    part: str
    theta_deg: float      # principal-axis angle in board coordinates, [0, 180)


@dataclass
class Observation:
    occupied: dict        # slot -> Seen
    occluded: set         # slots we cannot judge (hand over it, or a low-confidence mask)


def orientation_deg(mask):
    """theta = 1/2 atan2(2 mu11, mu20 - mu02): the mask's long-axis angle."""
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:
        return 0.0
    return float(0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])) % 180)


def observe(detections, H, board, occupy_frac=0.3, occlude_frac=0.05, min_score=0.5, hand_label="hand"):
    """Warp each mask onto the board (1 px = 1 mm) and measure its overlap with every slot."""
    size = (board.width_mm, board.height_mm)
    warped = [(d, cv2.warpPerspective(d.mask.astype(np.uint8), H, size, flags=cv2.INTER_NEAREST) > 0)
              for d in detections]
    occupied, occluded = {}, set()
    for slot, (x0, y0, x1, y1) in board.slots.items():
        best, best_frac = None, occupy_frac
        for d, wm in warped:
            frac = wm[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))].mean()
            if d.label == hand_label or d.score < min_score:
                if frac >= occlude_frac:
                    occluded.add(slot)
            elif frac >= best_frac:
                best, best_frac = (d.label, wm), frac
        if best and slot not in occluded:
            occupied[slot] = Seen(best[0], orientation_deg(best[1]))
    return Observation(occupied, occluded)
