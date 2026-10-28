"""Check the camera rig from one frame of the printed board.

    python scripts/check_rig.py frame.png [config/board_paper.json]

Prints rho, the camera's pixels per board mm measured along the printed ruler. Fails (exit 1) if the
config has no ruler, or any of the board's markers isn't found in the frame. The ruler's ends and
length come from the config, so a different ruler needs no code change.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/check_rig.py` finds the package
from knowforge.board import ARUCO_DICT, Board  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "board_paper.json"


class RigError(Exception):
    pass


def rig_rho(image, board):
    """Camera px per board mm along the ruler: |H(to) - H(from)| / length_mm, H = board mm -> image px.

    H is fitted to all the board's markers, so every one must be visible. The ruler's two end points are
    projected into the image and must be length_mm +- tol_mm apart in board mm (config sanity).
    """
    if not board.ruler:
        raise RigError("config has no ruler")
    r = board.ruler
    a, b = np.array(r["from"], float), np.array(r["to"], float)
    length, tol = float(r["length_mm"]), float(r.get("tol_mm", 1))
    if abs(np.linalg.norm(b - a) - length) > tol:
        raise RigError(f"ruler end points are {np.linalg.norm(b - a):.1f} mm apart, config says {length:g} +- {tol:g}")

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT)).detectMarkers(gray)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}
    missing = sorted(set(board.markers) - set(found))
    if missing:
        raise RigError(f"marker(s) not found: {missing}")
    H, _ = cv2.findHomography(np.concatenate([board.marker_corners(k) for k in sorted(board.markers)]),
                              np.concatenate([found[k] for k in sorted(board.markers)]), cv2.RANSAC, 3.0)
    if H is None:
        raise RigError("could not fit a homography to the markers")
    pts = cv2.perspectiveTransform(np.array([[a, b]], np.float32), H)[0]   # board mm -> image px
    return float(np.linalg.norm(pts[1] - pts[0]) / length)


def main(argv):
    if not 2 <= len(argv) <= 3:
        print(__doc__)
        return 2
    image = cv2.imread(argv[1], cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"can't read {argv[1]}")
        return 1
    try:
        rho = rig_rho(image, Board.load(argv[2] if len(argv) == 3 else DEFAULT_CONFIG))
    except RigError as e:
        print(f"FAIL: {e}")
        return 1
    print(f"rho = {rho:.3f} px/mm")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
