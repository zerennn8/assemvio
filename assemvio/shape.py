"""Wires found by their edges, never by hue: the first witness (colour.py is the second). Local, no model.

A plugged lead is a narrow strip with a sharp edge on both sides that runs unbroken from the block's front
face out over the paper: black plug first, then insulation. So, on the paper-normalized board, in the block's
own frame (x along the block, y away from its face):
  1. edge contrast: at each point, how much darker a strip 1.0-2.8 mm wide is than the paper just outside BOTH
     its edges, in the best single channel. A soft shadow fades out, so it has no sharp second edge.
  2. trace: the best unbroken strip from START_MM to END_MM in front of the face, by dynamic programming. It is
     as strong as its weakest 2 mm, so a printed label, a ruler tick or a gap ends it.
  3. the strip's position at the face picks the terminal (block.assign, the rule colour.py uses too).
  4. the wire's colour is read from the strip's centre line past the plug (observe.classify_color).
A strip that starts at the face is required, so a lead lying in front of a terminal but not plugged in is not a wire.

Measured on test_photos (20 frames, Dec 22): the weakest 2 mm of a real lead scored 23.9 or more; the
strongest thing that was not a lead scored 7.6. Tuned on the frames it was scored on, one block, white paper:
re-check on new ones.
"""
import cv2
import numpy as np

from .block import assign
from .observe import classify_color

PX = 10                                    # px per mm the block's front is resampled to
MARGIN_MM = 8.0                            # looked at past each end of the block: a wire at T1 or T8 may bend outwards
START_MM, END_MM = 1.0, 16.0               # the trace, in front of the face (from 1: the block's own edge shadow)
COLOUR_MM = (10.0, 20.0)                   # insulation: the black plugs end by 9 mm
WIDTHS_MM = (1.0, 1.4, 1.8, 2.3, 2.8)      # insulation ~1.3, plug ~2.3
EDGE_GAP_MM, EDGE_MM = 0.3, 0.6            # skip the blurred edge, then average this much paper each side
SOLID = 30.0        # edge contrast (grey levels) that scores 1.0; half of it, 15, is the default pass mark (0.5)
FAINT = 0.3         # a strip scoring under this is not reported at all; from here to the pass mark is UNSURE
CONTRAST_CAP = 60.0
CENTRE = 0.05        # small pull to where the uncapped contrast peaks: the cap flattens the top of a dark strip, and
                     # without this the trace ran along the plateau's left edge, up to 0.8 mm off centre
SEPARATE_MM = 1.8   # two leads are at least this far apart, centre to centre
MIN_GAP = 0.7       # of a pitch: closer than this at the face, the weaker strip is the stronger one's blur or shadow
ROW_STEP = 2        # trace every 0.2 mm
BEND = 2            # the strip may move this many px sideways per step (45 degrees)
WEAKEST_MM = 2.0
BOUNDARY = 0.08     # a strip within this fraction of a pitch of the line between two holes: too close to call
BOUNDARY_3 = 0.2    # the same with a corner marker covered: hiding one in turn on 43 photos (Dec 29) moved a wire along
                    # the block by up to 0.9 mm (0.17 of a pitch), and once by 2.45 mm

# A wire that isn't pushed in shows paper between the block's face and its black plug. A plug is 2.3 mm wide, so the
# middle of a 1.6 mm window is dark on a seated one; the bare metal pin of a loose one is 0.64 mm and can't hide the paper.
SEAT_MM = (0.2, 3.5)        # looked at, in front of the face
SEAT_HALF_MM = 0.8
SEAT_PAPER = 0.5            # brighter than this share of white paper is paper, not plug


def _front(norm, pose, px_per_mm):
    """The paper in front of the block, straightened: row = mm from the face x PX, column = mm along x PX."""
    far = COLOUR_MM[1] + 1
    width = pose.length_mm + 2 * MARGIN_MM
    o = pose.p0 - MARGIN_MM * pose.u
    src = np.float32([o, o + width * pose.u, o + far * pose.n]) * px_per_mm
    size = (int(width * PX), int(far * PX))
    dst = np.float32([[0, 0], [size[0], 0], [0, size[1]]])
    return cv2.warpAffine(norm, cv2.getAffineTransform(src, dst), size, borderMode=cv2.BORDER_REPLICATE)


def _edge_contrast(front, widths_mm=WIDTHS_MM):
    """Per pixel: how much darker the best-fitting strip centred there is than the paper on both its sides.
    (capped, for the score; uncapped, for finding the centre)."""
    g = cv2.blur(front.astype(np.float32), (1, 5))
    w = g.shape[1]
    total = np.cumsum(np.pad(g, ((0, 0), (1, 0), (0, 0))), axis=1)

    def mean(a, b):
        a, b = np.clip(a, 0, w), np.clip(b, 0, w)
        return (total[:, b] - total[:, a]) / np.maximum(b - a, 1)[None, :, None]
    x, gap, side = np.arange(w), round(EDGE_GAP_MM * PX), round(EDGE_MM * PX)
    best = np.full(g.shape[:2], -np.inf, np.float32)
    for width in widths_mm:
        n = round(width * PX)
        a = x - n // 2
        b = a + n
        inside, left, right = mean(a, b), mean(a - gap - side, a - gap), mean(b + gap, b + gap + side)
        fit = np.minimum(left - inside, right - inside).max(axis=2)
        fit[:, (a - gap - side < 0) | (b + gap + side > w)] = -CONTRAST_CAP   # no paper to compare with
        best = np.maximum(best, fit)
    best = np.maximum(best, -CONTRAST_CAP / 3)
    return np.minimum(best, CONTRAST_CAP), best


def _best_strip(contrast):
    """Column of the strongest unbroken strip at each row (dynamic programming, face outwards)."""
    total, moves = contrast[-1].copy(), []
    for row in contrast[-2::-1]:
        padded = np.pad(total, BEND, constant_values=-1e6)
        options = np.stack([padded[j:j + len(total)] - abs(j - BEND) for j in range(2 * BEND + 1)])
        pick = options.argmax(axis=0)
        total = row + options.max(axis=0)
        moves.append(pick - BEND)
    cols = [int(total.argmax())]
    for move in reversed(moves):
        cols.append(int(np.clip(cols[-1] + move[cols[-1]], 0, contrast.shape[1] - 1)))
    return np.array(cols)


def _colour(front, contrast, col):
    """Colour name of the insulation, following the strip on from column col at COLOUR_MM[0]; None = can't tell."""
    hsv, half = cv2.cvtColor(front, cv2.COLOR_BGR2HSV), round(0.2 * PX)
    pixels = []
    for y in range(round(COLOUR_MM[0] * PX), min(round(COLOUR_MM[1] * PX), len(front))):
        lo = max(col - 1, 0)
        window = contrast[y, lo:col + 2]
        if window.max() > SOLID * FAINT:
            col = lo + int(window.argmax()) if window.max() > contrast[y, col] else col
            pixels.append(hsv[y, max(col - half, 0):col + half + 1])
    if not pixels:
        return None, None
    median = np.median(np.concatenate(pixels), axis=0)
    return classify_color(median), median


def find_wires(norm, pose, block, px_per_mm, reach_mm=15.0, boundary=BOUNDARY):
    """One dict per plugged lead: part ("red wire", or "wire" if its colour can't be told), terminal, score (0..1),
    end_mm (at the face) and other_mm (END_MM out) in board mm, dist_mm, hsv, path_mm (the strip, board mm)."""
    front = _front(norm, pose, px_per_mm)
    contrast, uncapped = _edge_contrast(front)
    ys = np.arange(round(START_MM * PX), round(END_MM * PX), ROW_STEP)
    left, pull = contrast[ys].copy(), CENTRE * uncapped[ys]
    window = round(WEAKEST_MM * PX / ROW_STEP)
    to_board = lambda col, y: pose.p0 + (col / PX - MARGIN_MM) * pose.u + (y / PX) * pose.n
    found = []
    for _ in range(block.holes):
        cols = _best_strip(left + pull)
        along = left[np.arange(len(ys)), cols]
        weakest = float(np.convolve(along, np.ones(window) / window, "valid").min())
        score = float(np.clip(weakest / SOLID, 0, 1))
        if score < FAINT:
            break
        for i, c in enumerate(cols):
            left[i, max(0, c - round(SEPARATE_MM * PX)):c + round(SEPARATE_MM * PX) + 1] = -CONTRAST_CAP / 3
        end = to_board(cols[:window].mean(), ys[:window].mean())
        terminal, along_mm, dist = assign(end, pose, block, reach_mm)
        if any(abs(along_mm - f["along_mm"]) < MIN_GAP * block.pitch_mm for f in found):
            continue   # two plugs cannot sit this close
        hole = (along_mm - block.hole1_mm) / block.pitch_mm
        if abs(hole % 1 - 0.5) < boundary:   # the holes differ by which side of a line it is on: don't guess
            score = min(score, FAINT)
        colour, hsv = _colour(front, contrast, int(cols[round((COLOUR_MM[0] - START_MM) * PX / ROW_STEP)]))
        found.append({"part": f"{colour} wire" if colour else "wire", "terminal": terminal, "score": score,
                      "end_mm": tuple(end), "other_mm": tuple(to_board(cols[-1], ys[-1])), "dist_mm": dist,
                      "along_mm": along_mm, "hsv": hsv, "path_mm": np.array([to_board(c, y) for c, y in zip(cols, ys)])})
    return found


def seat_gaps(norm, pose, rows, px_per_mm):
    """For each of find_wires' rows: mm of bare paper between the block's face and the wire's plug. On the 6-hole row's
    photos (Dec 30, 401 wires in 58 layouts, all taken as pushed in) 1 read 0.8 or more; the same photos with the
    wires moved 1 mm out read 0.9 to 1.8. The moved wires are simulated: re-check on real ones."""
    front = _front(norm, pose, px_per_mm).max(axis=2) / 190
    ys, half = np.arange(round(SEAT_MM[0] * PX), round(SEAT_MM[1] * PX)), round(SEAT_HALF_MM * PX)
    out = []
    for r in rows:
        rel = r["path_mm"] - pose.p0
        cols = np.interp(ys, (rel @ pose.n) * PX, (rel @ pose.u + MARGIN_MM) * PX).round().astype(int)
        out.append(sum(float(np.median(front[y, max(c - half, 0):c + half + 1])) > SEAT_PAPER
                       for y, c in zip(ys, cols)) / PX)
    return out
