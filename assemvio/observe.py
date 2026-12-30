"""Segmentation masks -> what is in each slot (the observed set O), in board coordinates."""
from dataclasses import dataclass, field
import numpy as np
import cv2


@dataclass
class Detection:          # one mask from a segmenter
    label: str            # the text prompt that found it, e.g. "red wire" or "hand"
    mask: np.ndarray      # bool, same size as the camera frame
    score: float


# Parts whose polarity shows as a visible mark: part -> the segmenter prompt for that mark.
# The mark is never a part itself; it only gives its body a direction.
POLARITY_MARKS = {"diode": "diode band"}


@dataclass
class Seen:
    part: str
    theta_deg: float      # principal-axis angle in board coordinates, [0, 180)
    direction_deg: float | None = None   # body centroid -> polarity mark, [0, 360); None = no mark seen


@dataclass
class Observation:
    occupied: dict        # slot -> Seen
    occluded: set         # slots we cannot judge (hand over it, or a low-confidence mask)
    scores: dict = field(default_factory=dict)   # slot -> the shape check's score of the strip that filled it (shape looks only)
    loose: set = field(default_factory=set)      # slots whose wire is there but not pushed in all the way (shape.seat_gaps)
    unknown: set = field(default_factory=set)    # slots holding a wire unlike every colour the model was taught (bayes.unfamiliar)


def orientation_deg(mask):
    """theta = 1/2 atan2(2 mu11, mu20 - mu02): the mask's long-axis angle."""
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:
        return 0.0
    return float(0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])) % 180)


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def direction_deg(body, marks, reach_mm=2):
    """atan2(mark centroid - body centroid), mod 360, in board mm (y grows downward).
    The mark is the one overlapping the body most, after growing the body by reach_mm, since a segmenter may
    cut a differently colored band out of the body mask. None if no mark touches the body, or if the
    mark sits on the body centroid (a mask of the whole part, not of the band)."""
    if not body.any():
        return None
    k = 2 * reach_mm + 1
    near = cv2.dilate(body.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    overlap = [(int((m & near).sum()), m) for m in marks]
    best = max(overlap, key=lambda o: o[0], default=(0, None))
    if best[0] == 0:
        return None
    dx, dy = _centroid(best[1]) - _centroid(body)
    if np.hypot(dx, dy) < 1.0:
        return None
    return float(np.degrees(np.arctan2(dy, dx)) % 360)


def classify_color(hsv, black_v=60, min_s=60):
    """Wire color from one OpenCV HSV triple (H in 0..179). None means "can't tell; keep the label it came with".
    Thresholds are a starting guess for a diffused-lamp bench; tune them on real frames."""
    h, s, v = (float(x) for x in hsv)
    if v < black_v:
        return "black"   # dark enough that hue is noise
    if s < min_s:
        return None      # white, grey, or washed out by glare
    if h < 10 or h >= 165:
        return "red"     # red wraps around H = 0; from 165, not 170: under the lamp red read 168-169 (Oct 29)
    if 10 <= h < 35:
        return "yellow"   # from 10, not 20: yellow insulation under the lamp read H 11-20 (Nov 1)
    if 35 <= h < 85:
        return "green"
    if 90 <= h < 130:
        return "blue"
    return None


def axis_projection(mask):
    """(pts, proj): the mask's pixel centers (x, y) and each one's position along the principal (long) axis,
    in the mask's own pixel units. proj is None for fewer than 2 pixels."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64) + 0.5   # pixel centers
    if len(pts) < 2:
        return pts, None
    c = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - c).T))
    return pts, (pts - c) @ vecs[:, -1]   # eigenvector of the largest eigenvalue = long axis


def tip_mean(pts, proj, tip_mm):
    """Centroid of the points pts (N x 2, mm) whose proj is within tip_mm of proj's minimum: one end's position,
    so one stray pixel can't move it. Shared by wire_ends and the colour witness; each passes its own pixels."""
    return pts[proj <= proj.min() + tip_mm].mean(axis=0)


def wire_ends(mask, tip_mm=2.0):
    """The two ends of a mask along its principal axis, in board mm.
    Each end is the centroid of the pixels within tip_mm of the extreme, so one stray pixel can't move it."""
    pts, proj = axis_projection(mask)
    if len(pts) == 0:
        return []
    if proj is None:
        return [pts.mean(axis=0)]
    return [tip_mean(pts, proj, tip_mm), tip_mean(pts, -proj, tip_mm)]


def _inside(pt, rect):
    x0, y0, x1, y1 = rect
    return x0 <= pt[0] < x1 and y0 <= pt[1] < y1


def is_wire(part):
    """Flexible parts are named "<color> wire" (the prompt, or the color override below)."""
    return "wire" in part


def _part(d, hsv):
    """The mask's own color beats the text prompt: a segmenter often returns the right wire for the wrong word."""
    if hsv is None or not is_wire(d.label):
        return d.label
    color = classify_color(np.median(hsv[d.mask], axis=0))
    return f"{color} wire" if color else d.label


def observe(detections, H_img2board, board, occupy_frac=0.3, occlude_frac=0.05, min_score=0.5, hand_label="hand",
            frame=None, tip_mm=2.0):
    """Warp each mask onto the board (1 px = 1 mm) and decide which slots it occupies.

    Board with zones: a mask occupies a slot only if one of its ends lies in that slot's insertion zone,
    so a wire routed across T2 on its way to T1 counts only for T1, and a thin tip still counts.
    Board without zones: the original rule, overlap with the slot rect >= occupy_frac.
    Occlusion (hand or low-confidence mask over a slot rect) works the same either way.
    frame (BGR, optional): read wire color from the median HSV inside each mask.
    Parts in POLARITY_MARKS also get direction_deg from their mark's mask (a diode's band).
    """
    size = (board.width_mm, board.height_mm)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if frame is not None else None
    warped = [(d, cv2.warpPerspective(d.mask.astype(np.uint8), H_img2board, size, flags=cv2.INTER_NEAREST) > 0)
              for d in detections]
    # Polarity marks are pulled out first: they only orient their body, never occupy or occlude a slot.
    # A low-confidence mark is dropped, so its part has no direction (the verifier then says UNKNOWN).
    mark_labels = set(POLARITY_MARKS.values())
    marks = {}
    for d, wm in warped:
        if d.label in mark_labels and d.score >= min_score:
            marks.setdefault(d.label, []).append(wm)
    warped = [(d, wm) for d, wm in warped if d.label not in mark_labels]

    def seen(d, wm):
        part = _part(d, hsv)
        mark = POLARITY_MARKS.get(part)
        return Seen(part, orientation_deg(wm), direction_deg(wm, marks.get(mark, [])) if mark else None)

    blocker = lambda d: d.label == hand_label or d.score < min_score
    occupied, occluded = {}, set()
    for slot, (x0, y0, x1, y1) in board.slots.items():
        best, best_frac = None, occupy_frac
        for d, wm in warped:
            frac = wm[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))].mean()
            if blocker(d):
                if frac >= occlude_frac:
                    occluded.add(slot)
            elif frac >= best_frac:
                best, best_frac = (d, wm), frac
        if best and slot not in occluded and not board.zones:
            occupied[slot] = seen(*best)

    if board.zones:
        claims = {}   # slot -> (score, detection, warped mask); highest score wins a contested zone
        for d, wm in warped:
            if blocker(d):
                continue
            for end in wire_ends(wm, tip_mm):
                for slot, zone in board.zones.items():
                    if _inside(end, zone) and (slot not in claims or d.score > claims[slot][0]):
                        claims[slot] = (d.score, d, wm)
        for slot, (_, d, wm) in claims.items():
            if slot not in occluded:
                occupied[slot] = seen(d, wm)
    return Observation(occupied, occluded)
