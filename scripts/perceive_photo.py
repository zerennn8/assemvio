"""Run SAM 3.1 on one board photo and score wire zone + color against test_photos/truth.json.

    python scripts/perceive_photo.py test_photos/01_baseline.png [--prompts wire] [--truth PATH] [--out PNG]

Photo -> H from the four markers (check_rig._fit) -> warped board at SEG_PX_PER_MM (normalize.warp_board) ->
paper-normalized (normalize.normalize_paper) -> perceive.segment (one paid call per prompt, cached) -> for
each wire mask: the zone T1-T6 it overlaps most (none under 30% of the zone's area), and its color from the
median HSV with 6 mm cut off each end (observe.classify_color). The result is an observe.Observation; each
zone is printed against truth with PASS/FAIL. Exit 0 all PASS, 1 any FAIL, 2 can't run.

The zone rule here is the one asked for this photo test (largest area overlap), not observe()'s rule (a wire
end inside the insertion zone); comparing the two on real photos is the point of having both.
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
from knowforge.observe import Observation, Seen, axis_projection, classify_color, is_wire, orientation_deg  # noqa: E402
from knowforge.perceive import PROMPTS, PerceiveError, save_overlay, segment  # noqa: E402
from knowforge.voice.budget import BudgetExceeded  # noqa: E402
from scripts.check_rig import DEFAULT_CONFIG, RigError, _fit, _gray  # noqa: E402

# Warped-board resolution sent to SAM. Camera 1 at zoom 250 gives rho ~5 px/mm (docs/HARDWARE.md); 6 keeps
# all of it without inventing much. 170 mm -> 1020 px.
SEG_PX_PER_MM = 6
END_MM = 6.0          # cut from each end before reading color: black shrouds and metal pins read red
MIN_ZONE_FRAC = 0.3   # a wire must cover this share of a zone's area to be in it
TRUTH = ROOT / "test_photos" / "truth.json"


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


def assign_zone(mask, zones, px_per_mm, min_frac=MIN_ZONE_FRAC):
    """(zone, fraction): the zone whose area the mask covers most, as a share of that zone's area.
    zone is None when the best share is under min_frac."""
    best, best_frac = None, 0.0
    for name, (x0, y0, x1, y1) in zones.items():
        r = [round(v * px_per_mm) for v in (x0, y0, x1, y1)]
        cell = mask[r[1]:r[3], r[0]:r[2]]
        frac = float(cell.sum()) / max(1, (r[2] - r[0]) * (r[3] - r[1]))
        if frac > best_frac:
            best, best_frac = name, frac
    return (best if best_frac >= min_frac else None), best_frac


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
        zone, frac = assign_zone(d.mask, board.zones, px_per_mm)
        color, hsv = wire_color(norm, d.mask, px_per_mm)
        part = f"{color} wire" if color else "wire"
        rows.append({"score": d.score, "zone": zone, "frac": frac, "part": part, "hsv": hsv})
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


def main(argv):
    ap = argparse.ArgumentParser(prog="perceive_photo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), help="one paid call each (default: all four)")
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--out", help="mask overlay PNG (default frames/<photo>_sam.png)")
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
        print(f"  {r['part']} (score {r['score']:.2f}): zone {r['zone'] or 'none'} "
              f"({100 * r['frac']:.0f}% of best zone), median HSV {hsv}")
    out = Path(args.out) if args.out else ROOT / "frames" / f"{Path(name).stem}_sam.png"
    save_overlay(_draw_zones(norm, board, SEG_PX_PER_MM), dets, out)
    print(f"overlay: {out}")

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
