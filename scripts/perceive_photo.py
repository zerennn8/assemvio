"""Run SAM 3.1 on one board photo and score wire zone + color against test_photos/truth.json.

    python scripts/perceive_photo.py test_photos/01_baseline.png [--prompts wire] [--truth PATH] [--out PNG]

Photo -> H from the four markers (check_rig._fit) -> warped board at SEG_PX_PER_MM (normalize.warp_board) ->
paper-normalized (normalize.normalize_paper) -> perceive.segment (one paid call per prompt, cached) -> for
each wire mask: its terminal, and its color from the median HSV with 6 mm cut off each end
(observe.classify_color). The result is an observe.Observation; each zone is printed against truth with
PASS/FAIL, and a debug image shows the wire ends against the block's holes. Exit 0 all PASS, 1 any FAIL,
2 can't run.

Terminal rule (builder's calls, Oct 28-29): the green terminal block is found by color on the normalized board
(knowforge/block.py, no SAM call); take the wire end nearest the block's front edge (observe.wire_ends); it
goes to the block hole nearest it along the block axis, if it lies within REACH_MM (15 mm) in front of the
front edge. The holes move and turn with the block; the printed paper columns play no part. SAM's "wire"
mask is the insulation only: it stops where the black shroud starts, ~7 mm in front of the block, so
requiring the end inside a zone (observe()'s rule) or area overlap finds nothing.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from knowforge.block import Block, BlockUnsure, assign, find_block  # noqa: E402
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


def _front_edge_dist(p, pose):
    """mm from p to the block's front edge (the segment p0 .. p0 + length u)."""
    d = p - pose.p0
    along = float(d @ pose.u)
    return float(np.hypot(along - np.clip(along, 0, pose.length_mm), d @ pose.n))


def wire_terminal(mask, pose, block, px_per_mm, reach_mm=REACH_MM):
    """{"terminal", "end_mm", "other_mm", "dist_mm", "along_mm"} for one wire mask in warped-board px.

    end_mm: the wire end nearest the block's front edge (both ends from observe.wire_ends). terminal: the
    block hole nearest that end along the block axis (knowforge/block.assign), if the end is at most reach_mm
    in front of the front edge (on or behind it is 0 mm); else None. dist_mm: that front distance."""
    ends = [np.asarray(e) / px_per_mm for e in wire_ends(mask, TIP_MM * px_per_mm)]
    if not ends:
        return {"terminal": None, "end_mm": None, "other_mm": None, "dist_mm": None, "along_mm": None}
    ends.sort(key=lambda e: _front_edge_dist(e, pose))
    end, other = ends[0], (ends[1] if len(ends) > 1 else ends[0])
    terminal, along, dist = assign(end, pose, block, reach_mm)
    return {"terminal": terminal, "end_mm": tuple(end), "other_mm": tuple(other), "dist_mm": dist,
            "along_mm": along}


def perceive(image, board, prompts, px_per_mm=SEG_PX_PER_MM, block=None):
    """(Observation, rows, normalized board, detections, block pose). rows: one dict per wire mask.
    The block is found by color before SAM is called, so a frame without it costs nothing."""
    block = block or Block.load()
    _, H = _fit(_gray(image), board)
    norm, gains, why = normalize_paper(warp_board(image, H, board, px_per_mm), px_per_mm)
    if norm is None:
        raise RigError(f"paper normalization skipped this photo: {why}")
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
        part = f"{color} wire" if color else "wire"
        rows.append(dict(t, score=d.score, zone=zone, part=part, hsv=hsv))
        if zone and (zone not in claims or d.score > claims[zone][0]):    # two wires in one zone: higher score
            claims[zone] = (d.score, Seen(part, orientation_deg(d.mask)))
    return Observation({z: s for z, (_, s) in claims.items()}, set()), rows, norm, dets, pose


def _draw_block(image, pose, block, px_per_mm, reach_mm=REACH_MM, bands=False):
    """The block's front edge (black), reach line (red) and hole lanes T1..Tn from the edge out to the reach
    line, in the block's own frame: they move and turn with it."""
    out = image.copy()
    p = lambda v: tuple(int(c) for c in np.round(np.asarray(v) * px_per_mm))
    half = block.pitch_mm / 2
    if bands:
        band = out.copy()
        for i in range(1, block.holes + 1):
            c = pose.hole_center(i, block)
            lane = [c - half * pose.u, c + half * pose.u, c + half * pose.u + reach_mm * pose.n,
                    c - half * pose.u + reach_mm * pose.n]
            cv2.fillPoly(band, [np.array([p(v) for v in lane], np.int32)], (255, 230, 200) if i % 2 else (200, 255, 230))
        out = cv2.addWeighted(band, 0.45, out, 0.55, 0)
    end = pose.p0 + pose.length_mm * pose.u
    cv2.line(out, p(pose.p0), p(end), (0, 0, 0), 1)                                          # front edge
    cv2.line(out, p(pose.p0 + reach_mm * pose.n), p(end + reach_mm * pose.n), (0, 0, 200), 1)  # reach limit
    for i in range(1, block.holes + 1):
        c = pose.hole_center(i, block)
        cv2.line(out, p(c), p(c + 2 * pose.n), (0, 100, 0), 1)
        cv2.putText(out, f"T{i}", p(c + (reach_mm + 3.5) * pose.n - 1.5 * pose.u), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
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
    board, block = Board.load(args.config), Block.load()
    try:
        obs, rows, norm, dets, pose = perceive(image, board, args.prompts, block=block)
    except (RigError, PerceiveError, BudgetExceeded, BlockUnsure) as e:
        print(f"FAIL: {e}")
        return 2

    for r in rows:
        hsv = "n/a" if r["hsv"] is None else ",".join(f"{v:.0f}" for v in r["hsv"])
        where = ("no end found" if r["end_mm"] is None else
                 f"end ({r['end_mm'][0]:.1f}, {r['end_mm'][1]:.1f}) mm, {r['dist_mm']:.1f} mm from the front edge")
        print(f"  {r['part']} (score {r['score']:.2f}): terminal {r['zone'] or 'none'}, {where}, median HSV {hsv}")
    stem = Path(name).stem
    out = Path(args.out) if args.out else ROOT / "frames" / f"{stem}_sam.png"
    save_overlay(_draw_block(norm, pose, block, SEG_PX_PER_MM), dets, out)
    print(f"overlay: {out}")
    debug = Path(args.debug_out) if args.debug_out else ROOT / "frames" / f"{stem}_ends.png"
    debug.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug), draw_terminal_debug(norm, pose, block, rows, SEG_PX_PER_MM))
    print(f"debug: {debug}")

    expected, ok = truth[name], True
    for zone in sorted(set(board.zones) | set(obs.occupied), key=lambda z: (len(z), z)):   # T7, T8 if seen
        got = obs.occupied[zone].part if zone in obs.occupied else None
        want = expected.get(zone)
        verdict = "PASS" if got == want else "FAIL"
        ok &= verdict == "PASS"
        print(f"{zone} = {got or 'empty':<12} truth {want or 'empty':<12} {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
