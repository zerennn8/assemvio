"""Check the camera rig from the printed board.

    python scripts/check_rig.py frame.png [config/board_paper.json]   # one saved frame
    python scripts/check_rig.py --list                                # delivered resolution of cameras 0-4
    python scripts/check_rig.py --live [--cam N] [--config PATH]      # live overlay, 's' saves to frames/, 'q' quits

rho is the camera's pixels per board mm measured along the printed ruler. It fails (exit 1) if the config
has no ruler, or any of the board's markers isn't found in the frame. The ruler's ends and length come
from the config, so a different ruler needs no code change. Live mode and file mode share one rho
computation (rig_report -> _fit).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/check_rig.py` finds the package
from knowforge.board import ARUCO_DICT, Board  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "board_paper.json"
PHOTO_DIR = ROOT / "frames"   # gitignored; test_photos/ is only for hand-copied photos
WANT_W, WANT_H = 3840, 2160
PANEL_PX_PER_MM = 4          # warped board view: 170 mm -> 680 px
REPORT_EVERY_S = 1.0
RED, GREEN, YELLOW, WHITE, BLACK = (0, 0, 255), (0, 200, 0), (0, 255, 255), (255, 255, 255), (0, 0, 0)


class RigError(Exception):
    pass


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _find_markers(gray):
    corners, ids, _ = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT)).detectMarkers(gray)
    return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


def _fit(gray, board):
    """(found markers, H) with H mapping board mm -> image px. Every board marker must be visible."""
    found = _find_markers(gray)
    missing = sorted(set(board.markers) - set(found))
    if missing:
        raise RigError(f"marker(s) not found: {missing}")
    ids = sorted(board.markers)
    H, _ = cv2.findHomography(np.concatenate([board.marker_corners(k) for k in ids]),
                              np.concatenate([found[k] for k in ids]), cv2.RANSAC, 3.0)
    if H is None:
        raise RigError("could not fit a homography to the markers")
    return found, H


def _rho(board, H):
    if not board.ruler:
        raise RigError("config has no ruler")
    r = board.ruler
    a, b = np.array(r["from"], float), np.array(r["to"], float)
    length, tol = float(r["length_mm"]), float(r.get("tol_mm", 1))
    if abs(np.linalg.norm(b - a) - length) > tol:
        raise RigError(f"ruler end points are {np.linalg.norm(b - a):.1f} mm apart, config says {length:g} +- {tol:g}")
    pts = cv2.perspectiveTransform(np.array([[a, b]], np.float32), H)[0]   # board mm -> image px
    return float(np.linalg.norm(pts[1] - pts[0]) / length)


def rig_rho(image, board):
    """Camera px per board mm along the ruler: |H(to) - H(from)| / length_mm, H = board mm -> image px.

    The ruler is checked before the image is touched, so a config without one fails even on a bad frame.
    """
    if not board.ruler:
        raise RigError("config has no ruler")
    _, H = _fit(_gray(image), board)
    return _rho(board, H)


def rig_report(image, board):
    """Everything the live overlay shows, without raising: ids, rho, H, sharpness, brightness, error."""
    gray = _gray(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    report = {"ids": [], "corners": {}, "H": None, "rho": None, "error": None,
              "sharpness": float(lap.var()), "brightness": float(gray.mean())}
    try:
        if not board.ruler:
            raise RigError("config has no ruler")
        found = _find_markers(gray)
        report["ids"] = sorted(set(found) & set(board.markers))
        report["corners"] = found
        found, H = _fit(gray, board)
        report["H"], report["rho"] = H, _rho(board, H)
    except RigError as e:
        report["error"] = str(e)
    return report


def render_overlay(frame, board, report):
    """Raw view (markers outlined) beside the warped board (zones, strip, park, ruler) with the numbers.

    A red banner across the top when fewer than all markers are found.
    """
    frame = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    side = round(board.height_mm * PANEL_PX_PER_MM)
    scale = side / frame.shape[0]
    raw = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), side), interpolation=cv2.INTER_AREA)
    for c in report["corners"].values():
        cv2.polylines(raw, [np.round(c * scale).astype(np.int32)], True, GREEN, 2)

    if report["H"] is not None:
        S = np.diag([PANEL_PX_PER_MM, PANEL_PX_PER_MM, 1.0])
        panel = cv2.warpPerspective(frame, S @ np.linalg.inv(report["H"]),
                                    (round(board.width_mm * PANEL_PX_PER_MM), side))
        def p(x, y):
            return round(x * PANEL_PX_PER_MM), round(y * PANEL_PX_PER_MM)
        for x0, y0, x1, y1 in board.zones.values():
            cv2.rectangle(panel, p(x0, y0), p(x1, y1), GREEN, 1)
        for rect in (board.strip_body, board.battery_park):
            if rect:
                cv2.rectangle(panel, p(*rect[:2]), p(*rect[2:]), (255, 160, 0), 1)
        if board.ruler:
            cv2.line(panel, p(*board.ruler["from"]), p(*board.ruler["to"]), YELLOW, 2)
    else:
        panel = np.zeros((side, round(board.width_mm * PANEL_PX_PER_MM), 3), np.uint8)

    out = np.hstack([raw, panel])
    n = len(board.markers)
    lines = [f"markers {' '.join(map(str, report['ids'])) or 'none'} ({len(report['ids'])}/{n})",
             f"rho {report['rho']:.3f} px/mm" if report["rho"] is not None else "rho n/a",
             f"sharpness {report['sharpness']:.0f}", f"brightness {report['brightness']:.0f}"]
    cv2.rectangle(out, (0, 44), (330, 44 + 26 * len(lines) + 8), BLACK, -1)
    for i, t in enumerate(lines):
        cv2.putText(out, t, (8, 68 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1, cv2.LINE_AA)
    if len(report["ids"]) < n:
        cv2.rectangle(out, (0, 0), (out.shape[1], 40), RED, -1)
        cv2.putText(out, f"ONLY {len(report['ids'])}/{n} MARKERS", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, WHITE, 2, cv2.LINE_AA)
    return out


def open_camera(index, factory=cv2.VideoCapture):
    """Open with DirectShow, ask for 3840x2160, print what was really delivered; fail unless it is 2160 rows."""
    cap = factory(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RigError(f"camera {index} did not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WANT_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WANT_H)
    frame = None
    for _ in range(3):   # the first frames after a mode change can still be the old size
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    if frame is None:
        cap.release()
        raise RigError(f"camera {index} opened but delivered no frames")
    h, w = frame.shape[:2]
    print(f"camera {index} delivered {w}x{h} (asked {WANT_W}x{WANT_H})")
    if h != WANT_H:
        cap.release()
        raise RigError(f"camera {index} delivered {w}x{h}, need {WANT_H} rows")
    return cap


def list_cameras(factory=cv2.VideoCapture, indices=range(5)):
    """Try each index, asking for 4K, and print the size it delivers. {index: (w, h) or None}."""
    result = {}
    for i in indices:
        cap = factory(i, cv2.CAP_DSHOW)
        size = None
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, WANT_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WANT_H)
            frame = None
            for _ in range(3):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            if frame is not None:
                size = (frame.shape[1], frame.shape[0])
        cap.release()
        result[i] = size
        print(f"camera {i}: {size[0]}x{size[1]}" if size else f"camera {i}: not available")
    return result


def _summary(r):
    if r["rho"] is None:
        return f"no rho: {r['error']}  (ids {r['ids']})"
    return (f"rho {r['rho']:.3f} px/mm  ids {r['ids']}  sharpness {r['sharpness']:.0f}"
            f"  brightness {r['brightness']:.0f}")


def run_live(cap, board, show=None, key=None, clock=time.monotonic, out_dir=PHOTO_DIR,
             stamp=lambda: time.strftime("%Y%m%d-%H%M%S")):
    """Show frames with the overlay; refresh the numbers once a second. 's' saves, 'q'/Esc quits."""
    if show is None:
        def show(img):
            cv2.imshow("check_rig", img)
    if key is None:
        def key():
            return cv2.waitKey(1) & 0xFF
    report, last = None, None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RigError("camera stopped delivering frames")
        now = clock()
        if last is None or now - last >= REPORT_EVERY_S:
            report, last = rig_report(frame, board), now
            print(_summary(report))
        overlay = render_overlay(frame, board, report)
        show(overlay)
        k = key()
        if k == ord("s"):
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            name = stamp()
            cv2.imwrite(str(out_dir / f"{name}.png"), frame)
            cv2.imwrite(str(out_dir / f"{name}_overlay.png"), overlay)
            print(f"saved {out_dir / name}.png and {name}_overlay.png")
        elif k in (ord("q"), 27):
            return 0


def main(argv):
    ap = argparse.ArgumentParser(prog="check_rig.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("frame", nargs="?", help="saved frame (file mode)")
    ap.add_argument("config_pos", nargs="?", metavar="config", help="board config (file mode)")
    ap.add_argument("--config", help="board config (default config/board_paper.json)")
    ap.add_argument("--live", action="store_true", help="live camera overlay")
    ap.add_argument("--list", action="store_true", help="list cameras 0-4 and their delivered resolution")
    ap.add_argument("--cam", type=int, default=0, help="camera index for --live")
    args = ap.parse_args(argv[1:])
    if args.live + args.list + (args.frame is not None) != 1:
        ap.error("give exactly one of: a frame file, --live, --list")

    if args.list:
        list_cameras()
        return 0
    try:
        board = Board.load(args.config or args.config_pos or DEFAULT_CONFIG)
        if args.live:
            cap = open_camera(args.cam)
            try:
                return run_live(cap, board)
            finally:
                cap.release()
                cv2.destroyAllWindows()
        image = cv2.imread(args.frame, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"can't read {args.frame}")
            return 1
        print(f"rho = {rig_rho(image, board):.3f} px/mm")
        return 0
    except RigError as e:
        print(f"FAIL: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
