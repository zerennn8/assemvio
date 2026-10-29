"""Check the camera rig from the printed board.

    python scripts/check_rig.py frame.png [config/board_paper.json]   # one saved frame
    python scripts/check_rig.py --list                                # delivered resolution of cameras 0-4
    python scripts/check_rig.py --live [--cam N] [--zoom N] [--baseline-w PX] [--min-rho-eff R] [--min-rows N] [--config PATH]   # live overlay, 's' saves to frames/, 'q' quits

rho is the camera's pixels per board mm measured along the printed ruler. A digital zoom raises rho without
adding detail, so the only gate is rho_eff = rho * edge_w_1x / w, with w the 10-90% edge width across the markers
and edge_w_1x the same width at zoom 100 (camera_settings.py baseline-w). It fails (exit 1) if rho_eff is below
--min-rho-eff (default MIN_RHO_EFF, 3.3), there is no baseline, the config has no ruler, or any of the board's markers isn't found in the frame. The ruler's ends and length come
from the config, so a different ruler needs no code change. Live mode and file mode share one rho
computation (rig_report -> _fit). The overlay shows the raw warped board beside the paper-normalized one.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/check_rig.py` finds the package
from knowforge.board import ARUCO_DICT, Board  # noqa: E402
from knowforge.hcache import HomographyCache  # noqa: E402
from knowforge.normalize import PAPER_PATCH_MM, PaperNormalizer, warp_board  # noqa: E402
from scripts.camera_settings import (CAMERA_CONFIG, ZOOM_SETTLE_S, apply_config, load_camera_json,  # noqa: E402
                                     set_zoom)

DEFAULT_CONFIG = ROOT / "config" / "board_paper.json"
PHOTO_DIR = ROOT / "frames"   # gitignored; test_photos/ is only for hand-copied photos
DEFAULT_SIZE = (1920, 1080)   # what we ask the camera for; 4K only when --size says so (USB 2 can't carry it)
MIN_ROWS = 1080                # fewest rows accepted; the real requirement is rho
# Effective px per board mm the rig needs (fail below); raw rho is never gated. Builder's call, Oct 28: 3.3, so
# camera 1 at ~320 mm and zoom 250 (rho_eff 3.39-3.55, docs/HARDWARE.md) passes.
MIN_RHO_EFF = 3.3
EDGE_PROFILES = (0.25, 0.5, 0.75)   # where along each marker edge a profile is taken
EDGE_STEP = 0.25                    # profile sample spacing, px
MIN_EDGE_CONTRAST = 30              # a profile with less dark-to-bright swing than this isn't an edge
OPEN_TIMEOUT_S = 10.0        # per backend, open + first reads; measured 6 s on camera 1 (5 s cut off a working open)
PANEL_PX_PER_MM = 4        # warped board view: 170 mm -> 680 px
REPORT_EVERY_S = 1.0
SCREEN_FILL = 0.9          # shown overlay uses at most this share of the screen (title bar, taskbar)
RED, GREEN, YELLOW, WHITE, BLACK = (0, 0, 255), (0, 200, 0), (0, 255, 255), (255, 255, 255), (0, 0, 0)
ORANGE = (0, 165, 255)     # "H cached" label only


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
    report = {"ids": [], "corners": {}, "H": None, "rho": None, "w": None, "rho_eff": None, "error": None,
              "baseline_w": baseline_w, "sharpness": float(lap.var()), "brightness": float(gray.mean()),
              "h_cached": False, "h_shift_mm": None, "h_warning": None}
    try:
        if not board.ruler:
            raise RigError("config has no ruler")
        found = _find_markers(gray)
        report["ids"] = sorted(set(found) & set(board.markers))
        report["corners"] = found
        report["w"] = edge_width(gray, {k: found[k] for k in report["ids"]})[0]
        found, H = _fit(gray, board)
        report["H"], report["rho"] = H, _rho(board, H)
        if baseline_w and report["w"]:
            report["rho_eff"] = report["rho"] * baseline_w / report["w"]
    except RigError as e:
        report["error"] = str(e)
    if hcache is not None:
        s = hcache.update(report["H"])
        report["H"], report["h_cached"], report["h_shift_mm"], report["h_warning"] = s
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
    if report["H"] is not None:
        panel = warp_board(frame, report["H"], board, PANEL_PX_PER_MM)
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


BACKENDS = (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF))


def _fourcc_str(cap):
    try:
        v = int(cap.get(cv2.CAP_PROP_FOURCC))
        s = v.to_bytes(4, "little").decode("latin1") if v > 0 else ""
    except (OverflowError, ValueError):
        s = ""
    return s if s.isprintable() and s.strip() else "?"


def _negotiate_blocking(index, factory, name, backend, abandoned, size, set_fourcc):
    """Open one backend, set MJPG BEFORE width/height (many UVC cameras only offer their big modes in MJPG;
    skipped when set_fourcc is False), ask for `size` and read what is really delivered. (cap or None, info); info["size"] None if no frames.

    `abandoned` is set by the caller on timeout: the capture is then released here, once the driver lets go."""
    cap = factory(index, backend)
    try:
        if not cap.isOpened():
            cap.release()
            return None, {"size": None, "fourcc": "?", "backend": name}
        if set_fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        frame = None
        for _ in range(3):   # the first frames after a mode change can still be the old size
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        size = (frame.shape[1], frame.shape[0]) if frame is not None else None
        return cap, {"size": size, "fourcc": _fourcc_str(cap), "backend": name}
    finally:
        if abandoned.is_set():
            cap.release()


def _negotiate(index, factory, name, backend, size, set_fourcc=True):
    """_negotiate_blocking under a timeout. A camera driver can hang in open or read (it froze VS Code),
    and nothing in OpenCV can interrupt that, so the work runs in a daemon thread we stop waiting for.
    On timeout: print "camera N: timed out via X" and return (None, info with timed_out=True)."""
    abandoned, box = threading.Event(), {}

    def work():
        try:
            box["result"] = _negotiate_blocking(index, factory, name, backend, abandoned, size, set_fourcc)
        except BaseException as e:   # re-raised in the caller's thread
            box["error"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(OPEN_TIMEOUT_S)
    if t.is_alive():
        abandoned.set()   # if the thread finishes after this, it releases the capture itself
        print(f"camera {index}: timed out via {name}")
        return None, {"size": None, "fourcc": "?", "backend": name, "timed_out": True}
    if "error" in box:
        raise box["error"]
    return box["result"]


def _negotiate_with_retry(index, factory, name, backend, size):
    """_negotiate with MJPG first; if that times out (some drivers hang on the FOURCC request), try the
    same backend once more without touching FOURCC."""
    cap, info = _negotiate(index, factory, name, backend, size)
    if info.get("timed_out"):
        print(f"camera {index}: retrying {name} without setting FOURCC")
        cap, info = _negotiate(index, factory, name, backend, size, set_fourcc=False)
    return cap, info


def _rows(info):
    return info["size"][1] if info["size"] else 0


def _open_best(index, factory, size, reopen_min=None):
    """DSHOW first; if it doesn't deliver the requested rows, retry the index on MSMF. Returns (cap, info, tried).

    cap is the best backend's open capture. If MSMF was worse than DSHOW, DSHOW is reopened only when it
    has at least reopen_min rows (None: never, list mode doesn't need the capture), else cap is None. The
    camera is never held open on two backends at once.
    """
    cap, info = _negotiate_with_retry(index, factory, *BACKENDS[0], size)
    tried = [info]
    if (cap is None and not info.get("timed_out")) or _rows(info) >= size[1]:
        return cap, info, tried   # not opened at all: MSMF won't do better; a hang is worth one MSMF try
    if cap is not None:
        cap.release()
    cap2, info2 = _negotiate_with_retry(index, factory, *BACKENDS[1], size)
    tried.append(info2)
    if cap2 is not None and _rows(info2) >= _rows(info):
        return cap2, info2, tried
    if cap2 is not None:
        cap2.release()
    if reopen_min is None or _rows(info) < reopen_min:
        return None, info, tried
    cap3, info3 = _negotiate_with_retry(index, factory, *BACKENDS[0], size)   # MSMF was worse: go back to DSHOW
    return cap3, info3, tried


def open_camera(index, factory=cv2.VideoCapture, min_rows=MIN_ROWS, size=DEFAULT_SIZE, settings_path=...):
    """Open camera `index`, ask for MJPG at `size` (default 1920x1080), print what was delivered and by which backend.

    DSHOW first, MSMF if DSHOW delivers fewer rows than asked. Fewer than min_rows rows is a RigError. Rows are
    only a sanity floor: whether the rig is good enough is decided by rho_eff (MIN_RHO_EFF), not by the size.
    Then config/camera.json (settings_path, default CAMERA_CONFIG; pass None to skip) is applied and read back.
    """
    if settings_path is ...:
        settings_path = CAMERA_CONFIG   # looked up now, not at def time, so tests can point it elsewhere
    cap, info, tried = _open_best(index, factory, size, reopen_min=min_rows)
    if all(t["size"] is None for t in tried):
        raise RigError(f"camera {index} did not open or delivered no frames")
    for t in tried[:-1] if cap is not None and info is tried[-1] else tried:
        if t["size"]:
            print(f"camera {index}: {t['backend']} delivered {t['size'][0]}x{t['size'][1]} {t['fourcc']}")
    if cap is None or _rows(info) < min_rows:
        if cap is not None:
            cap.release()
        got = ", ".join(f"{t['backend']} {t['size'][0]}x{t['size'][1]}" for t in tried if t["size"])
        raise RigError(f"camera {index} delivered {got}; need {min_rows} rows (asked {size[0]}x{size[1]})")
    w, h = info["size"]
    print(f"camera {index} delivered {w}x{h} {info['fourcc']} via {info['backend']} (asked {size[0]}x{size[1]})")
    apply_config(cap, settings_path)
    return cap


def list_cameras(factory=cv2.VideoCapture, indices=range(5), size=DEFAULT_SIZE):
    """Try each index the way open_camera does (MJPG, `size`, DSHOW then MSMF) and print what each delivers.

    {index: {"size", "fourcc", "backend"} or None}. The camera is released straight away.
    """
    result = {}
    for i in indices:
        cap, _, tried = _open_best(i, factory, size)
        if cap is not None:
            cap.release()
        best = max((t for t in tried if t["size"]), key=_rows, default=None)
        result[i] = best
        if best is None:
            print(f"camera {i}: not available")
            continue
        for t in tried:
            if t is not best and t["size"]:
                print(f"camera {i}: {t['size'][0]}x{t['size'][1]} {t['fourcc']} via {t['backend']} (not used)")
        w, h = best["size"]
        print(f"camera {i}: {w}x{h} {best['fourcc']} via {best['backend']}")
    return result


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


def _size_arg(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"{text!r} is not WxH, e.g. 1920x1080")


def main(argv):
    ap = argparse.ArgumentParser(prog="check_rig.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("frame", nargs="?", help="saved frame (file mode)")
    ap.add_argument("config_pos", nargs="?", metavar="config", help="board config (file mode)")
    ap.add_argument("--config", help="board config (default config/board_paper.json)")
    ap.add_argument("--live", action="store_true", help="live camera overlay")
    ap.add_argument("--list", action="store_true", help="list cameras 0-4 and their delivered resolution")
    ap.add_argument("--cam", type=int, default=0, help="camera index for --live")
    ap.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH",
                    help="resolution to request (default 1920x1080); 4K only if you say 3840x2160")
    ap.add_argument("--zoom", type=int, help="set the camera's own zoom (CAP_PROP_ZOOM) after open; never a crop")
    ap.add_argument("--baseline-w", type=float,
                    help="edge width in px at zoom 100 (default: edge_w_1x from config/camera.json)")
    ap.add_argument("--min-rho-eff", type=float, default=MIN_RHO_EFF, metavar="R",
                    help=f"fail below this effective px per board mm (default {MIN_RHO_EFF:g})")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS,
                    help="fewest frame rows --live accepts (default 1080); rho decides pass/fail")
    args = ap.parse_args(argv[1:])
    if args.live + args.list + (args.frame is not None) != 1:
        ap.error("give exactly one of: a frame file, --live, --list")

    if args.list:
        list_cameras(size=args.size)
        return 0
    cam_json = load_camera_json(CAMERA_CONFIG)
    baseline = args.baseline_w if args.baseline_w is not None else cam_json.get("edge_w_1x")
    try:
        board = Board.load(args.config or args.config_pos or DEFAULT_CONFIG)
        if args.live:
            cap = open_camera(args.cam, min_rows=args.min_rows, size=args.size)
            if args.zoom is not None:
                set_zoom(cap, args.zoom)
            zoom_changed = args.zoom is not None or (cam_json.get("zoom_explicit") and "zoom" in cam_json.get("props", {}))
            try:
                return run_live(cap, board, baseline_w=baseline, settle_s=ZOOM_SETTLE_S if zoom_changed else 0.0,
                                min_rho_eff=args.min_rho_eff)
            finally:
                cap.release()
                cv2.destroyAllWindows()
        image = cv2.imread(args.frame, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"can't read {args.frame}")
            return 1
        r = rig_report(image, board, baseline_w=baseline)
        if r["error"]:
            raise RigError(r["error"])
        w = f"{r['w']:.2f} px" if r["w"] is not None else "n/a"
        if r["rho_eff"] is None:
            print(f"rho = {r['rho']:.3f} px/mm  w = {w}  rho_eff n/a  FAIL: "
                  + (NO_BASELINE if not baseline else "no marker edge measured"))
            return 1
        ok = rho_ok(r, args.min_rho_eff)
        print(f"rho = {r['rho']:.3f} px/mm  w = {w}  rho_eff = {r['rho_eff']:.3f} px/mm  "
              f"{'PASS' if ok else 'FAIL'} (need rho_eff >= {args.min_rho_eff:g})")
        return 0 if ok else 1
    except RigError as e:
        print(f"FAIL: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
