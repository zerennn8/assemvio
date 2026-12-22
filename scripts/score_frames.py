"""Score the committed frames (test_photos/ + truth.json) terminal by terminal: missed / wrong / extra / unsure.

    python scripts/score_frames.py

One table per check: the shape check (assemvio/shape.py) and the colour check (assemvio/colour.py), each alone.
Offline: no camera, no model. Every terminal in hardware.TERMINALS is scored, the empty ones too (empty where truth
is empty is correct). A frame whose terminal block can't be placed is "unsure" on every terminal. truth.json entries
without a committed photo (the example_* placeholders) are skipped.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `python scripts/score_frames.py` finds the package
import cv2  # noqa: E402

from assemvio import hardware  # noqa: E402
from assemvio.blind_eval import format_score_table, score_frame  # noqa: E402
from assemvio.block import Block, find_block  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.colour import colour_observation  # noqa: E402
from assemvio.normalize import normalize_paper, warp_board  # noqa: E402
from assemvio.shape import find_wires  # noqa: E402
from assemvio.vision.rig import _fit, _gray  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "test_photos"
PX = 6   # px per board mm, as vision.photo.SEG_PX_PER_MM


def _placed(img, board, block):
    """(normalized board, block pose, gains), or None if the board or the block can't be placed."""
    try:
        _, H_board2img = _fit(_gray(img), board)
    except Exception:
        return None
    norm, gains, _ = normalize_paper(warp_board(img, H_board2img, board, PX), PX)
    pose = None if norm is None else find_block(norm, PX, board, block)
    return None if pose is None or not pose.ok else (norm, pose, gains)


def colour_reading(img, board, block):
    """({slot: part}, unsure slots) from the colour check; every terminal unsure if the block can't be placed."""
    placed = _placed(img, board, block)
    if placed is None:
        return {}, set(hardware.TERMINALS)
    obs, _ = colour_observation(placed[0], placed[1], block, PX)
    return {s: o.part for s, o in obs.occupied.items()}, set()


def shape_reading(img, board, block):
    """({slot: part}, unsure slots) from the shape check; a strip under the pass mark makes its terminal unsure."""
    placed = _placed(img, board, block)
    if placed is None:
        return {}, set(hardware.TERMINALS)
    wires = [w for w in find_wires(placed[0], placed[1], block, PX) if w["terminal"]]
    unsure = {w["terminal"] for w in wires if w["score"] < hardware.SHAPE_MIN_SCORE}
    return {w["terminal"]: w["part"] for w in wires if w["terminal"] not in unsure}, unsure


def score_committed(photos=PHOTOS, reading=colour_reading):
    """{photo name: score_frame(...)} for every truth.json entry whose photo is committed."""
    truth = json.loads((photos / "truth.json").read_text())
    board, block = Board.load(ROOT / "config" / "board_paper.json"), Block.load()
    frames = {}
    for name, want in truth.items():
        path = photos / name
        if not path.exists():
            continue
        observed, unsure = reading(cv2.imread(str(path), cv2.IMREAD_COLOR), board, block)
        frames[name] = score_frame(observed, want, unsure)
    return frames


def main(argv=None):
    for name, reading in (("shape", shape_reading), ("colour", colour_reading)):
        print(f"{name} check")
        print(format_score_table(score_committed(reading=reading)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
