"""Run SAM 3.1 on one board photo and score wire zone + color against test_photos/truth.json.

    python scripts/perceive_photo.py test_photos/01_baseline.png [--prompts wire] [--truth PATH] [--out PNG]

Photo -> H from the four markers (check_rig._fit) -> warped board at SEG_PX_PER_MM (normalize.warp_board) ->
paper-normalized (normalize.normalize_paper) -> perceive.segment (one paid call per prompt, cached) -> for
each wire mask: its terminal, and its color from the median HSV with 6 mm cut off each end
(observe.classify_color). The result is an observe.Observation; each zone is printed against truth with
PASS/FAIL, and a debug image shows the wire ends against the block's holes. Exit 0 all PASS, 1 any FAIL,
2 can't run.

Terminal rule (builder's calls, Oct 28-29): the green terminal block is found by color on the normalized board
(assemvio/block.py, no SAM call); take the wire end nearest the block's front edge (observe.wire_ends); it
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio.redact import redact  # noqa: E402
from assemvio.block import Block, BlockUnsure  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.perceive import PROMPTS, PerceiveError, save_overlay  # noqa: E402
from assemvio.budget import BudgetExceeded  # noqa: E402
from assemvio.camera import RigError  # noqa: E402
from assemvio.vision.photo import SEG_PX_PER_MM, TRUTH, _draw_block, draw_terminal_debug, perceive  # noqa: E402
from assemvio.vision.rig import DEBUG_DIR, DEFAULT_CONFIG  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser(prog="perceive_photo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), help="one paid call each (default: all four)")
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--out", help="mask overlay PNG (default debug/<photo>_sam.png)")
    ap.add_argument("--debug-out", help="wire ends vs terminal columns PNG (default debug/<photo>_ends.png)")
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
        print(redact(f"FAIL: {e}"))
        return 2

    for r in rows:
        hsv = "n/a" if r["hsv"] is None else ",".join(f"{v:.0f}" for v in r["hsv"])
        where = ("no end found" if r["end_mm"] is None else
                 f"end ({r['end_mm'][0]:.1f}, {r['end_mm'][1]:.1f}) mm, {r['dist_mm']:.1f} mm from the front edge")
        print(f"  {r['part']} (score {r['score']:.2f}): terminal {r['zone'] or 'none'}, {where}, median HSV {hsv}")
    stem = Path(name).stem
    out = Path(args.out) if args.out else DEBUG_DIR / f"{stem}_sam.png"
    save_overlay(_draw_block(norm, pose, block, SEG_PX_PER_MM), dets, out)
    print(f"overlay: {out}")
    debug = Path(args.debug_out) if args.debug_out else DEBUG_DIR / f"{stem}_ends.png"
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
