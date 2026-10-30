"""One photo -> SAM masks -> wire ends -> terminals (used by scripts/perceive_photo.py).

Moved verbatim from scripts/ in the Assemvio rename; bodies unchanged."""
from pathlib import Path
import cv2
import numpy as np
from assemvio import hardware
from assemvio.block import Block, BlockUnsure, assign, find_block
from assemvio.normalize import normalize_paper, warp_board
from assemvio.observe import (Observation, Seen, axis_projection, classify_color, is_wire,
                               orientation_deg, wire_ends)
from assemvio.perceive import segment
from assemvio.plan import ALLOWED_COLOURS
from assemvio.camera import RigError
from assemvio.vision.rig import _fit, _gray

ROOT = Path(__file__).resolve().parents[2]


# Warped-board resolution sent to SAM. Camera 1 at zoom 250 gives rho ~5 px/mm (docs/HARDWARE.md); 6 keeps
# all of it without inventing much. 170 mm -> 1020 px.
SEG_PX_PER_MM = 6
END_MM = 6.0          # cut from each end before reading color: black shrouds and metal pins read red
REACH_MM = 15.0       # a wire end this far in front still counts: seen up to 9.1 mm (builder, Oct 29)
TIP_MM = 2.0          # an end is the centroid of the mask within this of its extreme (as observe.wire_ends)
TRUTH = ROOT / "test_photos" / "truth.json"
END_DOT, OTHER_DOT = (255, 0, 255), (160, 160, 160)   # debug image: the end that picks the terminal / the far end


def wire_color(image, mask, px_per_mm, end_mm=END_MM):
    """(color, median HSV) of the mask's pixels more than end_mm from either end along its long axis.
    (None, None) if nothing is left once the ends are cut."""
    pts, proj = axis_projection(mask)
    if proj is None:
        return None, None
    cut = end_mm * px_per_mm
    keep = (proj >= proj.min() + cut) & (proj <= proj.max() - cut)
    if not keep.any():
        return None, None
    xy = np.floor(pts[keep]).astype(int)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[xy[:, 1], xy[:, 0]]
    med = np.median(hsv, axis=0)
    return classify_color(med), med


def _front_edge_dist(p, pose):
    """mm from p to the block's front edge (the segment p0 .. p0 + length u)."""
    d = p - pose.p0
    along = float(d @ pose.u)
    return float(np.hypot(along - np.clip(along, 0, pose.length_mm), d @ pose.n))


def wire_terminal(mask, pose, block, px_per_mm, reach_mm=REACH_MM):
    """{"terminal", "end_mm", "other_mm", "dist_mm", "along_mm"} for one wire mask in warped-board px.

    end_mm: the wire end nearest the block's front edge (both ends from observe.wire_ends). terminal: the
    block hole nearest that end along the block axis (assemvio/block.assign), if the end is at most reach_mm
    in front of the front edge (on or behind it is 0 mm); else None. dist_mm: that front distance."""
    ends = [np.asarray(e) / px_per_mm for e in wire_ends(mask, TIP_MM * px_per_mm)]
    if not ends:
        return {"terminal": None, "end_mm": None, "other_mm": None, "dist_mm": None, "along_mm": None}
    ends.sort(key=lambda e: _front_edge_dist(e, pose))
    end, other = ends[0], (ends[1] if len(ends) > 1 else ends[0])
    terminal, along, dist = assign(end, pose, block, reach_mm)
    return {"terminal": terminal, "end_mm": tuple(end), "other_mm": tuple(other), "dist_mm": dist,
            "along_mm": along}


def perceive(image, board, prompts, px_per_mm=SEG_PX_PER_MM, block=None, info=None):
    """(Observation, rows, normalized board, detections, block pose). rows: one dict per wire mask.
    The block is found by color before SAM is called, so a frame without it costs nothing.
    info: a dict to fill with what else this frame knew ("gains": the paper-normalization gains)."""
    block = block or Block.load()
    _, H_board2img = _fit(_gray(image), board)
    norm, gains, why = normalize_paper(warp_board(image, H_board2img, board, px_per_mm), px_per_mm)
    if norm is None:
        raise RigError(f"paper normalization skipped this photo: {why}")
    if info is not None:
        info["gains"] = gains
    print("paper gains (BGR) " + " ".join(f"{g:.3f}" for g in gains))
    pose = find_block(norm, px_per_mm, board, block)
    if pose is None:
        raise RigError("terminal block not found (no green blob of its size)")
    print(pose)
    if not pose.ok:
        raise BlockUnsure(str(pose))   # before SAM: don't pay to assign wires to holes we can't number
    dets = segment(norm, prompts)
    rows, claims = [], {}
    for d in dets:
        if not is_wire(d.label):
            continue
        t = wire_terminal(d.mask, pose, block, px_per_mm)
        zone = t["terminal"]
        color, hsv = wire_color(norm, d.mask, px_per_mm)
        # A query that names a colour ("yellow wire") keeps it: its own pixels may read nothing, or the lamp's
        # colour, and the colour witness is the independent check on that (crosscheck). Only a bare "wire"
        # query takes the pixel colour.
        part = d.label if d.label.split()[:1] and d.label.split()[0] in ALLOWED_COLOURS and d.label.endswith(" wire")             else f"{color} wire" if color else "wire"
        rows.append(dict(t, score=d.score, zone=zone, part=part, hsv=hsv))
        if zone and (zone not in claims or d.score > claims[zone][0]):    # two wires in one zone: higher score
            claims[zone] = (d.score, Seen(part, orientation_deg(d.mask)))
    return (Observation({z: s for z, (_, s) in claims.items()}, set(), {z: sc for z, (sc, _) in claims.items()}),
            rows, norm, dets, pose)


def _draw_block(image, pose, block, px_per_mm, reach_mm=REACH_MM, bands=False):
    """The block's front edge (black), reach line (red) and hole lanes T1..Tn from the edge out to the reach
    line, in the block's own frame: they move and turn with it."""
    out = image.copy()
    p = lambda v: tuple(int(c) for c in np.round(np.asarray(v) * px_per_mm))
    half = block.pitch_mm / 2
    if bands:
        band = out.copy()
        for i, _ in enumerate(hardware.TERMINALS, 1):
            c = pose.hole_center(i, block)
            lane = [c - half * pose.u, c + half * pose.u, c + half * pose.u + reach_mm * pose.n,
                    c - half * pose.u + reach_mm * pose.n]
            cv2.fillPoly(band, [np.array([p(v) for v in lane], np.int32)], (255, 230, 200) if i % 2 else (200, 255, 230))
        out = cv2.addWeighted(band, 0.45, out, 0.55, 0)
    end = pose.p0 + pose.length_mm * pose.u
    cv2.line(out, p(pose.p0), p(end), (0, 0, 0), 1)                                          # front edge
    cv2.line(out, p(pose.p0 + reach_mm * pose.n), p(end + reach_mm * pose.n), (0, 0, 200), 1)  # reach limit
    for i, name in enumerate(hardware.TERMINALS, 1):
        c = pose.hole_center(i, block)
        cv2.line(out, p(c), p(c + 2 * pose.n), (0, 100, 0), 1)
        cv2.putText(out, name, p(c + (reach_mm + 3.5) * pose.n - 1.5 * pose.u), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 100, 0), 1, cv2.LINE_AA)
    return out


def answer_crop(norm, pose, block, px_per_mm, reach_mm=REACH_MM, margin_mm=10.0):
    """The normalized board around the block (its depth behind the front edge, the reach band in front, plus
    margin_mm), with the hole lanes and T1..Tn labels drawn: what Spark sees in ANSWER mode."""
    drawn = _draw_block(norm, pose, block, px_per_mm, reach_mm, bands=True)
    corners = [pose.p0 - pose.depth_mm * pose.n, pose.p0 + pose.length_mm * pose.u - pose.depth_mm * pose.n,
               pose.p0 + reach_mm * pose.n, pose.p0 + pose.length_mm * pose.u + reach_mm * pose.n]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    h, w = drawn.shape[:2]
    x0, x1 = (int(np.clip(round(v * px_per_mm), 0, w)) for v in (min(xs) - margin_mm, max(xs) + margin_mm))
    y0, y1 = (int(np.clip(round(v * px_per_mm), 0, h)) for v in (min(ys) - margin_mm, max(ys) + margin_mm))
    return drawn[y0:y1, x0:x1].copy()


def draw_terminal_debug(image, pose, block, rows, px_per_mm, reach_mm=REACH_MM):
    """Hole lanes from the block's front edge out to the reach line, front edge and reach line, T1..Tn labels,
    and each wire's ends: END_DOT on the end that picks the terminal (with its terminal and distance),
    OTHER_DOT on the far end."""
    out = _draw_block(image, pose, block, px_per_mm, reach_mm, bands=True)
    p = lambda x, y: (round(x * px_per_mm), round(y * px_per_mm))
    for r in rows:
        if r["end_mm"] is None:
            continue
        cv2.circle(out, p(*r["other_mm"]), 4, OTHER_DOT, -1)
        ex, ey = p(*r["end_mm"])
        label = f"{r['terminal'] or 'none'} {r['dist_mm']:.1f}mm {r['part']}"
        cv2.putText(out, label, (ex + 9, ey + 4 + 14 * rows.index(r)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(out, (ex, ey), 5, END_DOT, -1)     # last, so nothing covers it
    return out
