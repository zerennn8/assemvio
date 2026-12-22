"""Zoom report: for every PNG in frames/, the marker px/mm the ViewGate sees.

apparent  = mean marker side in px / marker size in mm (what the camera really delivers per board mm)
corrected = the same, times edge_w_1x / measured edge width (the old rho_eff the gate used to compare)

No shape check, no model, no camera: it only reads the saved frames. Run: python scripts/zoom_report.py [--dir frames]
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assemvio.board import Board  # noqa: E402
from assemvio.camera import CAMERA_CONFIG, load_camera_json  # noqa: E402
from assemvio.mentor import find_board, marker_px_per_mm  # noqa: E402
from assemvio.vision.rig import DEFAULT_CONFIG  # noqa: E402


DERIVED = ("_ends", "_overlay", "_shape", "_sam")   # _sam: overlays saved before Dec 22, 2026


def measure(path, board, baseline_w):
    """(apparent, corrected) px/mm for one image, or None if the board's markers aren't found in it."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    markers = {}
    _, H = find_board(img, board, markers)
    if H is None:
        return None
    return marker_px_per_mm(img, markers, board), marker_px_per_mm(img, markers, board, baseline_w)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(ROOT / "frames"))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args(argv)
    board = Board.load(args.config)
    baseline_w = load_camera_json(CAMERA_CONFIG).get("edge_w_1x")
    print(f"{'frame':44} {'apparent':>9} {'corrected':>10}")
    for path in sorted(Path(args.dir).glob("*.png")):
        if path.stem.endswith(DERIVED):
            continue   # debug drawings made from a frame (warped board, overlay), not camera frames
        got = measure(path, board, baseline_w)
        print(f"{path.name:44} " + ("   no board (markers not found)" if got is None else f"{got[0]:9.2f} {got[1]:10.2f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
