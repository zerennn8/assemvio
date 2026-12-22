"""Wires found by colour alone (HSV, no shape check) on the same normalized frame: the shape check's second witness.

For each wire colour: pixels of that colour (observe.classify_color's thresholds, per pixel), minus the
block grown by BLOCK_GROW_MM, inside a band in front of the block (along the block, from just behind its
front edge out to reach_mm). Each blob of at least MIN_AREA_MM2 is one wire; its point nearest the block's
front edge (the mean of its own pixels within TIP_MM of
its nearest one, observe.tip_mean, the same 2 mm the shape check's wire ends average) goes through
block.assign, the same hole rule the shape check uses. So the two witnesses share the geometry and differ in how they find the wire: sharp edges vs a colour threshold.

Black is not a wire colour here: every plug has a black shroud, so a black blob in front of the block is
not evidence of a black wire. Green is the block's own colour. On slots holding either, or a part that
isn't a wire, colour abstains (crosscheck.disagreements).
"""
import cv2
import numpy as np

from .block import assign
from .normalize import too_dim
from .observe import Observation, Seen, orientation_deg, tip_mean

WIRE_COLOURS = ("red", "blue", "yellow")
HUES = {"red": ((0, 10), (165, 180)), "blue": ((90, 130),), "yellow": ((10, 35),)}   # as classify_color
# (min S, min V) per colour, stricter than classify_color's (60, 60): under the cyan lamp the paper gains
# boost red ~1.6x, so black shrouds and print read red or blue at S ~75-80, V ~80-90 (medians over the 10
# Oct 28 frames). Insulation medians: red S 140 V 156, blue S 137 V 96. Blue V doesn't separate, so blue
# relies on S. Yellow (Nov 1, 3 real frames, wire masks, after paper normalization): H 11-20 (median 16), S ~150,
# V ~240 at the wire end; the old hue range 20-35 never matched. Hue starts at 10 where red (H < 10) stops,
# so the two don't overlap; the green block is H 43-87. Floors are red's numbers, still under S's 5th percentile
# (94) and V's minimum (127) of the yellow end pixels. Tune on new light.
MIN_SV = {"red": (90, 100), "blue": (100, 60), "yellow": (90, 100)}
BLOCK_GROW_MM = 1.0              # the block's anti-aliased edge and shadow are not wire
BEHIND_MM = 2.0                  # the band starts this far behind the front edge (a wire end on the edge)
# A wire seen edge-on shows ~0.6 mm wide in pieces (overnight frames: ~3 mm2 in all inside the band). Close
# CLOSE_MM to join the pieces, then keep blobs >= MIN_AREA_MM2. Swept over 29 real frames (19 overnight,
# 01_baseline, 9 Oct 28): close 1 mm + 2 mm2 -> 0 missed, 0 wrong, 0 extra (no close + 3 mm2 missed 5;
# 1.5 mm2 added false blobs). Tuned on the frames it was scored on: re-check on new frames.
CLOSE_MM = 1.0
MIN_AREA_MM2 = 2.0
# Real insulation runs away from the block; printed ink in front of it (zone labels, ticks) doesn't. Oct 29 live
# run: the label "T2 - (black lead)" read blue in front of T4 as a stroke 0.5-0.7 mm tall, while real wires ran
# 3-56 mm. A blob must run >= MIN_RUN_MM away from the block (builder), measured out to reach + CONTINUE_MM so
# a wire first seen near the reach limit isn't cut short. Black shrouds can read as a colour too, running 5-8 mm
# from the block face, which the run rule keeps; so insulation must also reach >= MIN_REACH_MM from the face
# (builder, Oct 29): shrouds ended by 8.7 mm, every real wire reached past 12 mm.
MIN_RUN_MM = 4.0
MIN_REACH_MM = 10.0
CONTINUE_MM = 10.0
# The end is the mean of the blob's pixels within TIP_MM of the face, not its single nearest pixel: on a slanted
# wire that pixel sits on one edge, and on oct29_144847 it put red in T3 at 10.8 mm along, 0.1 mm past the T2/T3
# line. The shape check's wire_ends average the same 2 mm. Only the math is shared: each witness passes its own pixels.
TIP_MM = 2.0


def colour_mask(hsv, colour):
    """bool mask of pixels confidently `colour`: classify_color's hue range with MIN_SV's floors."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = np.zeros(h.shape, bool)
    for lo, hi in HUES[colour]:
        hue |= (h >= lo) & (h < hi)
    min_s, min_v = MIN_SV[colour]
    return hue & (s >= min_s) & (v >= min_v)


def colour_observation(norm, pose, block, px_per_mm, reach_mm=15.0, gains=None):
    """(Observation, rows) of the wires colour alone can see. rows: {"part", "terminal", "end_mm", "dist_mm",
    "area_mm2"} per blob, for logs.
    gains: the paper-normalization gains for this frame. If any is above normalize.MAX_GAIN the light is too
    dim for these thresholds and the witness abstains: nothing seen, so the shape check's wires become UNSURE."""
    if too_dim(gains):
        return Observation({}, set()), []
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    ys, xs = np.mgrid[0:norm.shape[0], 0:norm.shape[1]]
    pts = np.stack([xs, ys], -1).astype(np.float32) / px_per_mm + 0.5 / px_per_mm
    rel = pts - pose.p0
    along, front = rel @ pose.u, rel @ pose.n
    band = ((along >= -block.pitch_mm) & (along <= pose.length_mm + block.pitch_mm)
            & (front >= -BEHIND_MM) & (front <= reach_mm + CONTINUE_MM))
    if pose.mask is not None and pose.mask.shape == band.shape:
        g = 2 * round(BLOCK_GROW_MM * px_per_mm) + 1
        band &= ~(cv2.dilate(pose.mask.astype(np.uint8), np.ones((g, g), np.uint8)) > 0)
    occupied, scores, rows = {}, {}, []
    for colour in WIRE_COLOURS:
        mask = colour_mask(hsv, colour).astype(np.uint8)
        k = 2 * round(CLOSE_MM * px_per_mm / 2) + 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        mask = (mask.astype(bool) & band).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / px_per_mm ** 2
            if area < MIN_AREA_MM2:
                continue
            blob = labels == i
            run = float(front[blob].max() - front[blob].min())
            if run < MIN_RUN_MM:
                continue   # a stroke with no continuation away from the block: ink, not insulation
            if front[blob].max() < MIN_REACH_MM:
                continue   # ends at the block face: a shroud, not insulation
            end = tip_mean(pts[blob], front[blob], TIP_MM)
            slot, _, dist = assign(end, pose, block, reach_mm)
            part = f"{colour} wire"
            rows.append({"part": part, "terminal": slot, "end_mm": tuple(end), "dist_mm": dist, "area_mm2": area})
            if slot and (slot not in occupied or area > scores[slot]):   # two blobs in one hole: the bigger
                occupied[slot], scores[slot] = Seen(part, orientation_deg(blob)), area
    return Observation(occupied, set()), rows
