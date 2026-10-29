"""Run SAM 3.1 on one board photo and score wire zone + color against test_photos/truth.json.

    python scripts/perceive_photo.py test_photos/01_baseline.png [--prompts wire] [--truth PATH] [--out PNG]

Photo -> H from the four markers (check_rig._fit) -> warped board at SEG_PX_PER_MM (normalize.warp_board) ->
paper-normalized (normalize.normalize_paper) -> perceive.segment (one paid call per prompt, cached) -> for
each wire mask: its terminal, and its color from the median HSV with 6 mm cut off each end
(observe.classify_color). The result is an observe.Observation; each zone is printed against truth with
PASS/FAIL, and a debug image shows the wire ends against the terminal columns. Exit 0 all PASS, 1 any FAIL,
2 can't run.

Terminal rule (builder's call, Oct 28): take the wire end nearest the strip body (observe.wire_ends); its x
picks the slot column (slots are contiguous 5 mm columns; zones have 1 mm gaps); it counts only if it lies
within REACH_MM (15 mm) of the zones' front edge. SAM's "wire" mask is the insulation only: on 01_baseline it stops
where the black shroud starts, ~7 mm in front of the zone, so requiring the end inside the zone (observe()'s
rule) or area overlap finds nothing.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from knowforge.board import Board  # noqa: E402
from knowforge.normalize import normalize_paper, warp_board  # noqa: E402
from knowforge.observe import (Observation, Seen, axis_projection, classify_color, is_wire,  # noqa: E402
                               orientation_deg, wire_ends)
from knowforge.perceive import PROMPTS, PerceiveError, save_overlay, segment  # noqa: E402
from knowforge.budget import BudgetExceeded  # noqa: E402
from scripts.check_rig import DEFAULT_CONFIG, RigError, _fit, _gray  # noqa: E402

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


def _rect_dist(p, rect):
    x0, y0, x1, y1 = rect
    return float(np.hypot(max(x0 - p[0], 0, p[0] - x1), max(y0 - p[1], 0, p[1] - y1)))


def front_edge(board):
    """(y of the zones' front edge in mm, +1 or -1): the edge facing away from the strip body, and which way
    "in front" runs. Strip above the zones (smaller y) -> the zones' bottom edge, +1."""
    zones = board.zones or board.slots
    zy0, zy1 = min(r[1] for r in zones.values()), max(r[3] for r in zones.values())
    strip = board.strip_body or (0, 0, 0, 0)
    strip_y = (strip[1] + strip[3]) / 2 if board.strip_body else zy0 - 1
    return (zy1, 1) if strip_y < (zy0 + zy1) / 2 else (zy0, -1)


def wire_terminal(mask, board, px_per_mm, reach_mm=REACH_MM):
    """{"terminal", "end_mm", "other_mm", "dist_mm"} for one wire mask in warped-board px.

    end_mm: the wire end nearest the strip body (both ends from observe.wire_ends). terminal: the slot whose
    [x0, x1) column holds that end's x, if the end is at most reach_mm in front of the zones' front edge
    (an end on or behind the edge is 0 mm); else None."""
    ends = [np.asarray(e) / px_per_mm for e in wire_ends(mask, TIP_MM * px_per_mm)]
    if not ends:
        return {"terminal": None, "end_mm": None, "other_mm": None, "dist_mm": None}
    zones = board.zones or board.slots
    target = board.strip_body or (min(r[0] for r in zones.values()), min(r[1] for r in zones.values()),
                                  max(r[2] for r in zones.values()), max(r[3] for r in zones.values()))
    ends.sort(key=lambda e: _rect_dist(e, target))
    end, other = ends[0], (ends[1] if len(ends) > 1 else ends[0])
    front, out = front_edge(board)
    dist = max(0.0, float(out * (end[1] - front)))
    column = next((s for s, (x0, _, x1, _) in sorted(board.slots.items()) if x0 <= end[0] < x1), None)
    terminal = column if dist <= reach_mm else None
    return {"terminal": terminal, "end_mm": tuple(end), "other_mm": tuple(other), "dist_mm": dist}


def perceive(image, board, prompts, px_per_mm=SEG_PX_PER_MM):
    """(Observation, rows, normalized board, detections). rows: one dict per wire mask."""
    _, H = _fit(_gray(image), board)
    norm, gains, why = normalize_paper(warp_board(image, H, board, px_per_mm), px_per_mm)
    if norm is None:
        raise RigError(f"paper normalization skipped this photo: {why}")
    print("paper gains (BGR) " + " ".join(f"{g:.3f}" for g in gains))
    dets = segment(norm, prompts)
    rows, claims = [], {}
    for d in dets:
        if not is_wire(d.label):
            continue
        t = wire_terminal(d.mask, board, px_per_mm)
        zone = t["terminal"]
        color, hsv = wire_color(norm, d.mask, px_per_mm)
        part = f"{color} wire" if color else "wire"
        rows.append(dict(t, score=d.score, zone=zone, part=part, hsv=hsv))
        if zone and (zone not in claims or d.score > claims[zone][0]):    # two wires in one zone: higher score
            claims[zone] = (d.score, Seen(part, orientation_deg(d.mask)))
    return Observation({z: s for z, (_, s) in claims.items()}, set()), rows, norm, dets


def _draw_zones(image, board, px_per_mm):
    out = image.copy()
    for name, (x0, y0, x1, y1) in board.zones.items():
        p0, p1 = (round(x0 * px_per_mm), round(y0 * px_per_mm)), (round(x1 * px_per_mm), round(y1 * px_per_mm))
        cv2.rectangle(out, p0, p1, (0, 160, 0), 1)
        cv2.putText(out, name, (p0[0], p1[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 0), 1, cv2.LINE_AA)
    return out


def draw_terminal_debug(image, board, rows, px_per_mm, reach_mm=REACH_MM):
    """Slot columns from the zones out to the reach line, front edge and reach line, T1-T6 labels, and each
    wire's ends: END_DOT on the end that picks the terminal (with its terminal and distance), OTHER_DOT far."""
    out = image.copy()
    p = lambda x, y: (round(x * px_per_mm), round(y * px_per_mm))
    zones = board.zones or board.slots
    front, d = front_edge(board)
    back = min(r[1] for r in zones.values()) if d > 0 else max(r[3] for r in zones.values())
    reach = front + d * reach_mm
    y0, y1 = sorted((back, reach))
    band = out.copy()
    for i, (name, (x0, _, x1, _)) in enumerate(sorted(board.slots.items())):
        cv2.rectangle(band, p(x0, y0), p(x1, y1), (255, 230, 200) if i % 2 else (200, 255, 230), -1)
    out = cv2.addWeighted(band, 0.45, out, 0.55, 0)
    xs = [v for r in board.slots.values() for v in (r[0], r[2])]
    for name, (x0, _, x1, _) in sorted(board.slots.items()):
        cv2.line(out, p(x0, y0), p(x0, y1), (0, 120, 0), 1)
        cv2.line(out, p(x1, y0), p(x1, y1), (0, 120, 0), 1)
        lx, ly = p(x0 + 0.6, reach + d * 3.5)
        cv2.putText(out, name, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 0), 1, cv2.LINE_AA)
    cv2.line(out, p(min(xs), front), p(max(xs), front), (0, 0, 0), 1)                   # front edge
    cv2.line(out, p(min(xs), reach), p(max(xs), reach), (0, 0, 200), 1)                  # reach limit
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


def main(argv):
    ap = argparse.ArgumentParser(prog="perceive_photo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), help="one paid call each (default: all four)")
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--out", help="mask overlay PNG (default frames/<photo>_sam.png)")
    ap.add_argument("--debug-out", help="wire ends vs terminal columns PNG (default frames/<photo>_ends.png)")
    args = ap.parse_args(argv[1:])

    name = Path(args.image).name
    truth = json.loads(Path(args.truth).read_text())
    if name not in truth:                     # checked before any paid call
        print(f"{name} is not in {args.truth}; add it first")
        return 2
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        print(f"can't read {args.image}")
        return 2
    board = Board.load(args.config)
    try:
        obs, rows, norm, dets = perceive(image, board, args.prompts)
    except (RigError, PerceiveError, BudgetExceeded) as e:
        print(f"FAIL: {e}")
        return 2

    for r in rows:
        hsv = "n/a" if r["hsv"] is None else ",".join(f"{v:.0f}" for v in r["hsv"])
        where = ("no end found" if r["end_mm"] is None else
                 f"end ({r['end_mm'][0]:.1f}, {r['end_mm'][1]:.1f}) mm, {r['dist_mm']:.1f} mm from the front edge")
        print(f"  {r['part']} (score {r['score']:.2f}): terminal {r['zone'] or 'none'}, {where}, median HSV {hsv}")
    stem = Path(name).stem
    out = Path(args.out) if args.out else ROOT / "frames" / f"{stem}_sam.png"
    save_overlay(_draw_zones(norm, board, SEG_PX_PER_MM), dets, out)
    print(f"overlay: {out}")
    debug = Path(args.debug_out) if args.debug_out else ROOT / "frames" / f"{stem}_ends.png"
    debug.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug), draw_terminal_debug(norm, board, rows, SEG_PX_PER_MM))
    print(f"debug: {debug}")

    expected, ok = truth[name], True
    for zone in sorted(board.zones):
        got = obs.occupied[zone].part if zone in obs.occupied else None
        want = expected.get(zone)
        verdict = "PASS" if got == want else "FAIL"
        ok &= verdict == "PASS"
        print(f"{zone} = {got or 'empty':<12} truth {want or 'empty':<12} {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
