"""Rig check: markers, rho and edge width, the live overlay (used by scripts/check_rig.py).

Moved verbatim from scripts/ in the Assemvio rename; bodies unchanged."""
import time
from pathlib import Path
import cv2
import numpy as np
from assemvio.board import ARUCO_DICT
from assemvio.hcache import HomographyCache
from assemvio.normalize import PAPER_PATCH_MM, PaperNormalizer, warp_board
from assemvio.camera import RigError
from assemvio.geometry import board_to_image

ROOT = Path(__file__).resolve().parents[2]


DEFAULT_CONFIG = ROOT / "config" / "board_paper.json"
PHOTO_DIR = ROOT / "frames"   # gitignored; test_photos/ is only for hand-copied photos
DEBUG_DIR = ROOT / "debug"    # gitignored; generated debug images (masks, wire ends), never inputs
# Effective px per board mm the rig needs (fail below); raw rho is never gated. Builder's call, Oct 28: 3.3, so
# camera 1 at ~320 mm and zoom 250 (rho_eff 3.39-3.55, docs/HARDWARE.md) passes.
MIN_RHO_EFF = 3.3
EDGE_PROFILES = (0.25, 0.5, 0.75)   # where along each marker edge a profile is taken
EDGE_STEP = 0.25                    # profile sample spacing, px
MIN_EDGE_CONTRAST = 30              # a profile with less dark-to-bright swing than this isn't an edge
PANEL_PX_PER_MM = 4        # warped board view: 170 mm -> 680 px
REPORT_EVERY_S = 1.0
SCREEN_FILL = 0.9          # shown overlay uses at most this share of the screen (title bar, taskbar)
RED, GREEN, YELLOW, WHITE, BLACK = (0, 0, 255), (0, 200, 0), (0, 255, 255), (255, 255, 255), (0, 0, 0)
ORANGE = (0, 165, 255)     # "H cached" label only


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _find_markers(gray):
    corners, ids, _ = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT)).detectMarkers(gray)
    return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


def _fit(gray, board, min_markers=None):
    """(found markers, H_board2img) with H_board2img mapping board mm -> image px. Every board marker must be visible,
    unless min_markers says fewer will do (only scripts/fit_wire_model.py asks for that)."""
    found = _find_markers(gray)
    ids = sorted(set(board.markers) & set(found))
    if len(ids) < (min_markers or len(board.markers)):
        raise RigError(f"marker(s) not found: {sorted(set(board.markers) - set(found))}")
    H_board2img, _ = cv2.findHomography(np.concatenate([board.marker_corners(k) for k in ids]),
                              np.concatenate([found[k] for k in ids]), cv2.RANSAC, 3.0)
    if H_board2img is None:
        raise RigError("could not fit a homography to the markers")
    return found, H_board2img


def _rho(board, H_board2img):
    if not board.ruler:
        raise RigError("config has no ruler")
    r = board.ruler
    a, b = np.array(r["from"], float), np.array(r["to"], float)
    length, tol = float(r["length_mm"]), float(r.get("tol_mm", 1))
    if abs(np.linalg.norm(b - a) - length) > tol:
        raise RigError(f"ruler end points are {np.linalg.norm(b - a):.1f} mm apart, config says {length:g} +- {tol:g}")
    pts = board_to_image(np.array([[a, b]], np.float32), H_board2img)[0]   # board mm -> image px
    return float(np.linalg.norm(pts[1] - pts[0]) / length)


def rig_rho(image, board):
    """Camera px per board mm along the ruler: |H(to) - H(from)| / length_mm, H = H_board2img.

    The ruler is checked before the image is touched, so a config without one fails even on a bad frame.
    """
    if not board.ruler:
        raise RigError("config has no ruler")
    _, H_board2img = _fit(_gray(image), board)
    return _rho(board, H_board2img)


def _rise_width(p, step):
    """10-90% rise width of one dark-to-bright profile, in px; None if it has no clean edge.

    Levels come from the 5th/95th percentiles (the two plateaus); the crossings are found walking out from
    the steepest point, with linear interpolation between samples."""
    dark, bright = np.percentile(p, 5), np.percentile(p, 95)
    if bright - dark < MIN_EDGE_CONTRAST:
        return None
    t10, t90 = dark + 0.1 * (bright - dark), dark + 0.9 * (bright - dark)
    k = int(np.argmax(np.diff(p)))
    i = k
    while i > 0 and p[i] >= t10:
        i -= 1
    j = k + 1
    while j < len(p) - 1 and p[j] <= t90:
        j += 1
    if p[i] >= t10 or p[j] <= t90:
        return None
    x10 = i + (t10 - p[i]) / (p[i + 1] - p[i])
    x90 = j - 1 + (t90 - p[j - 1]) / (p[j] - p[j - 1])
    return float((x90 - x10) * step)


def edge_width(gray, corners):
    """(median w, all widths): 10-90% rise width in raw-frame px across the outer edges of each marker.

    Three profiles per edge (EDGE_PROFILES along it), perpendicular, from the black border out to the white
    margin. Half-length 0.12 x marker side, so the inside end stays within the border cell (1/6 of the side
    for a 4x4 ArUco marker). Optics and focus set w; a digital zoom of k stretches it k times."""
    gray = _gray(gray).astype(np.float32)
    widths = []
    for c in corners.values():
        c = np.asarray(c, np.float64).reshape(4, 2)
        center = c.mean(0)
        side = np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)])
        half = max(4.0, 0.12 * side)
        t = np.arange(-half, half + EDGE_STEP / 2, EDGE_STEP)
        for i in range(4):
            a, b = c[i], c[(i + 1) % 4]
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([-d[1], d[0]])
            if np.dot((a + b) / 2 - center, n) < 0:
                n = -n                              # point outward: dark border -> white margin
            for f in EDGE_PROFILES:
                pts = (a + f * (b - a)) + t[:, None] * n
                prof = cv2.remap(gray, pts[:, 0].astype(np.float32).reshape(1, -1),
                                 pts[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE).ravel()
                w = _rise_width(prof, EDGE_STEP)
                if w is not None:
                    widths.append(w)
    return (float(np.median(widths)) if widths else None), widths


def rig_report(image, board, baseline_w=None, hcache=None):
    """Everything the live overlay shows, without raising: ids, rho, w, rho_eff, H, sharpness, brightness, error.

    rho_eff = rho * baseline_w / w: rho counts pixels, and a digital zoom adds pixels without detail. w (edge
    width in px) grows with that zoom by the same factor, so rho_eff stays at the camera's real resolution.
    With an hcache (HomographyCache), a frame missing markers gets the last full solve as H (h_cached True) so
    the board can still be drawn; it is still an error with no rho, so it never passes."""
    gray = _gray(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    report = {"ids": [], "corners": {}, "H_board2img": None, "rho": None, "w": None, "rho_eff": None, "error": None,
              "baseline_w": baseline_w, "sharpness": float(lap.var()), "brightness": float(gray.mean()),
              "h_cached": False, "h_shift_mm": None, "h_warning": None}
    try:
        if not board.ruler:
            raise RigError("config has no ruler")
        found = _find_markers(gray)
        report["ids"] = sorted(set(found) & set(board.markers))
        report["corners"] = found
        report["w"] = edge_width(gray, {k: found[k] for k in report["ids"]})[0]
        found, H_board2img = _fit(gray, board)
        report["H_board2img"], report["rho"] = H_board2img, _rho(board, H_board2img)
        if baseline_w and report["w"]:
            report["rho_eff"] = report["rho"] * baseline_w / report["w"]
    except RigError as e:
        report["error"] = str(e)
    if hcache is not None:
        s = hcache.update(report["H_board2img"])
        report["H_board2img"], report["h_cached"], report["h_shift_mm"], report["h_warning"] = s
    return report


def render_overlay(frame, board, report, normalizer=None):
    """Raw view (markers outlined) beside the warped board (zones, strip, park, ruler) with the numbers.

    A red banner across the top when fewer than all markers are found. `normalizer` (a PaperNormalizer kept
    across frames) lets an occluded paper patch reuse the last good gains; without one, such a frame is skipped.
    """
    normalizer = normalizer or PaperNormalizer()
    frame = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    side = round(board.height_mm * PANEL_PX_PER_MM)
    scale = side / frame.shape[0]
    raw = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), side), interpolation=cv2.INTER_AREA)
    for c in report["corners"].values():
        cv2.polylines(raw, [np.round(c * scale).astype(np.int32)], True, GREEN, 2)

    why = None
    if report["H_board2img"] is not None:
        panel = warp_board(frame, report["H_board2img"], board, PANEL_PX_PER_MM)
        norm, gains, why = normalizer(panel, PANEL_PX_PER_MM)   # on the clean warp, before anything is drawn
        if norm is None:
            norm = np.full_like(panel, 40)   # skipped frame: a dark placeholder, never a half-trusted image
            cv2.putText(norm, "SKIPPED: " + why, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        elif why:
            cv2.putText(norm, why, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLACK, 1, cv2.LINE_AA)
        def p(x, y):
            return round(x * PANEL_PX_PER_MM), round(y * PANEL_PX_PER_MM)
        for x0, y0, x1, y1 in board.zones.values():
            cv2.rectangle(panel, p(x0, y0), p(x1, y1), GREEN, 1)
        for rect in (board.strip_body, board.battery_park):
            if rect:
                cv2.rectangle(panel, p(*rect[:2]), p(*rect[2:]), (255, 160, 0), 1)
        if board.ruler:
            cv2.line(panel, p(*board.ruler["from"]), p(*board.ruler["to"]), YELLOW, 2)
        for im in (panel, norm):
            x0, y0, x1, y1 = PAPER_PATCH_MM
            cv2.rectangle(im, p(x0, y0), p(x1, y1), (255, 255, 0), 1)   # where the paper is sampled
        if report.get("h_cached"):
            # below the red "ONLY n/4 MARKERS" banner (top 40 px), which a cached H always comes with
            cv2.rectangle(panel, (0, 48), (150, 80), ORANGE, -1)
            cv2.putText(panel, "H cached", (8, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 2, cv2.LINE_AA)
    else:
        panel = norm = np.zeros((side, round(board.width_mm * PANEL_PX_PER_MM), 3), np.uint8)
        gains = None

    out = np.hstack([raw, panel, norm])   # raw frame | warped board | warped + paper-normalized
    n = len(board.markers)
    lines = [f"markers {' '.join(map(str, report['ids'])) or 'none'} ({len(report['ids'])}/{n})",
             f"rho {report['rho']:.3f} px/mm" if report["rho"] is not None else "rho n/a",
             f"edge w {report['w']:.2f} px" if report["w"] is not None else "edge w n/a",
             f"rho_eff {report['rho_eff']:.3f} px/mm" if report["rho_eff"] is not None else "rho_eff n/a",
             f"sharpness {report['sharpness']:.0f}", f"brightness {report['brightness']:.0f}",
             "paper gains " + (" ".join(f"{g:.2f}" for g in gains) + (" (BGR, reused)" if why else " (BGR)")
                               if gains is not None else "n/a")]
    cv2.rectangle(out, (0, 44), (330, 44 + 26 * len(lines) + 8), BLACK, -1)
    for i, t in enumerate(lines):
        cv2.putText(out, t, (8, 68 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1, cv2.LINE_AA)
    if len(report["ids"]) < n:
        cv2.rectangle(out, (0, 0), (out.shape[1], 40), RED, -1)
        cv2.putText(out, f"ONLY {len(report['ids'])}/{n} MARKERS", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, WHITE, 2, cv2.LINE_AA)
    return out


NO_BASELINE = "no edge_w_1x baseline: run camera_settings.py baseline-w, or pass --baseline-w"


def rho_ok(report, min_rho_eff=MIN_RHO_EFF):
    """The gate: rho_eff, not rho. No baseline or no edge measured means no pass."""
    return report is not None and report["rho_eff"] is not None and report["rho_eff"] >= min_rho_eff


def _summary(r, min_rho_eff=MIN_RHO_EFF):
    if r["rho"] is None:
        return f"no rho: {r['error']}  (ids {r['ids']})" + ("  H cached" if r.get("h_cached") else "")
    w = f"w {r['w']:.2f} px" if r["w"] is not None else "w n/a"
    if r["rho_eff"] is None:
        eff = "rho_eff n/a FAIL (" + (NO_BASELINE if not r["baseline_w"] else "no marker edge measured") + ")"
    else:
        eff = (f"rho_eff {r['rho_eff']:.3f} px/mm {'PASS' if rho_ok(r, min_rho_eff) else 'FAIL'}"
               f" (need {min_rho_eff:g})")
    return (f"rho {r['rho']:.3f} px/mm  {w}  {eff}  ids {r['ids']}  sharpness {r['sharpness']:.0f}"
            f"  brightness {r['brightness']:.0f}")


def _settling_view(frame, left_s):
    side = 680
    view = cv2.resize(frame, (max(1, round(frame.shape[1] * side / frame.shape[0])), side))
    view = view if view.ndim == 3 else cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(view, (0, 0), (view.shape[1], 40), YELLOW, -1)
    cv2.putText(view, f"ZOOM SETTLING {left_s:.1f} s", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, BLACK, 2, cv2.LINE_AA)
    return view


def screen_size():
    """(w, h) of the primary screen in the px a window is laid out in; (1920, 1080) if it can't be asked."""
    try:
        import ctypes
        u = ctypes.windll.user32
        w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return w, h
    except (AttributeError, OSError):
        pass
    return 1920, 1080


def fit_to_screen(img, screen):
    """img shrunk (never enlarged) to fit SCREEN_FILL of the screen, aspect kept. Display only: saves are full size."""
    s = min(SCREEN_FILL * screen[0] / img.shape[1], SCREEN_FILL * screen[1] / img.shape[0])
    if s >= 1:
        return img
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def run_live(cap, board, show=None, key=None, clock=time.monotonic, out_dir=PHOTO_DIR,
             stamp=lambda: time.strftime("%Y%m%d-%H%M%S"), baseline_w=None, settle_s=0.0,
             min_rho_eff=MIN_RHO_EFF, screen=None):
    """Show frames with the overlay; refresh the numbers once a second. 's' saves, 'q'/Esc quits.

    For settle_s after start (a zoom change: the zoom ramps over a couple of seconds) no readings are taken.
    What is shown is scaled to fit `screen` (default: this screen); 's' saves the full-size overlay.
    Returns 0 if the last report had rho_eff >= min_rho_eff, else 1."""
    screen = screen or screen_size()
    hcache, normalizer = HomographyCache(board), PaperNormalizer()
    if show is None:
        def show(img):
            cv2.imshow("check_rig", img)
    if key is None:
        def key():
            return cv2.waitKey(1) & 0xFF
    report, last, noted = None, None, None
    hold_until = clock() + settle_s if settle_s else None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RigError("camera stopped delivering frames")
        now = clock()
        if hold_until is not None and now < hold_until:
            if noted is None or now - noted >= REPORT_EVERY_S:
                print(f"zoom settling: readings start in {hold_until - now:.1f} s")
                noted = now
            show(fit_to_screen(_settling_view(frame, hold_until - now), screen))
            if key() in (ord("q"), 27):
                return 1
            continue
        if last is None or now - last >= REPORT_EVERY_S:
            report, last = rig_report(frame, board, baseline_w=baseline_w, hcache=hcache), now
            if report["h_warning"]:
                print(report["h_warning"])
            print(_summary(report, min_rho_eff))
        overlay = render_overlay(frame, board, report, normalizer)
        show(fit_to_screen(overlay, screen))
        k = key()
        if k == ord("s"):
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            name = stamp()
            cv2.imwrite(str(out_dir / f"{name}.png"), frame)
            cv2.imwrite(str(out_dir / f"{name}_overlay.png"), overlay)
            print(f"saved {out_dir / name}.png and {name}_overlay.png")
        elif k in (ord("q"), 27):
            return 0 if rho_ok(report, min_rho_eff) else 1
