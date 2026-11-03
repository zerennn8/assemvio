"""What the vote's frames saw: python scripts/vote_diagnose.py mentor_20261029-144601_step1.png

Prints the frame and the next three saved frames of the same step within 120 s (the "next" replay of
vote_regression.py): filename, time, then SAM's and colour's wire per terminal with the wire-end position in
board mm. Cache replay only: the SAM budget is forced to 0 here."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

from assemvio.block import Block  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.colour import colour_observation  # noqa: E402
from assemvio.vision.photo import SEG_PX_PER_MM, perceive  # noqa: E402
from scripts import vote_regression as vr  # noqa: E402


def readings(path, board, block):
    """(sam rows, colour rows) of one saved frame: dicts with part, terminal/zone, end_mm."""
    info = {}
    _, rows, norm, _, pose = perceive(cv2.imread(str(path), cv2.IMREAD_COLOR), board, ["wire"], block=block, info=info)
    _, crows = colour_observation(norm, pose, block, SEG_PX_PER_MM, gains=info.get("gains"))
    return rows, crows


def fmt(p):
    return "none" if p is None else f"({p[0]:.1f}, {p[1]:.1f})"


def main(argv):
    vr.replay_only()
    board, block = Board.load(ROOT / "config" / "board_paper.json"), Block.load()
    first = FRAMES_DIR / argv[1]
    step = vr.step_of(first)
    later = [q for q in sorted(FRAMES_DIR.glob(f"mentor_*_step{step}.png"), key=vr.stamp_of)
             if 0 < vr.seconds(q) - vr.seconds(first) <= vr.WINDOW_S]
    for p in [first] + later[:3]:
        print(f"\n{p.name}  t={vr.seconds(p) - vr.seconds(first):+d} s")
        try:
            sam, colour = readings(p, board, block)
        except Exception as e:
            print(f"  no reading: {type(e).__name__}: {e}")
            continue
        for r in sam:
            print(f"  SAM    {r['part']:<12} terminal {r['zone'] or 'none':<4} end {fmt(r['end_mm'])} score {r['score']:.2f}")
        for r in colour:
            print(f"  colour {r['part']:<12} terminal {r['terminal'] or 'none':<4} end {fmt(r['end_mm'])}")
    return 0


FRAMES_DIR = ROOT / "frames"

if __name__ == "__main__":
    sys.exit(main(sys.argv))
