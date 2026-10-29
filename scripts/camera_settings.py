"""Save and re-apply the camera's UVC settings, so every capture run sees the same image.

    python scripts/camera_settings.py save [--cam 1] [--size 1920x1080] [--zoom N] [--out config/camera.json]
    python scripts/camera_settings.py zoom-range [--cam 1] [--size 1920x1080] [--config config/board_paper.json]
    python scripts/camera_settings.py baseline-w [--cam 1] [--size 1920x1080] [--config config/board_paper.json]

`save` opens the camera (DSHOW), reads every property below as the driver has it now (set them first in
the camera's own app, or Windows' camera settings) and writes config/camera.json. Capture code calls
apply_settings() right after opening: it sets each saved value, reads it back, and warns if the driver
didn't take it (UVC drivers silently ignore values they dislike, and auto modes override manual ones).

Zoom is the exception: it is stored and re-applied only when it was set with --zoom ("zoom_explicit"). A
zoom merely read back at save time (often 100 = 1x) would otherwise reset a zoom set elsewhere on every open.
Zoom here is always the camera's own CAP_PROP_ZOOM, never a software crop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/camera_settings.py` finds the package

CAMERA_CONFIG = ROOT / "config" / "camera.json"
DEFAULT_SIZE = (1920, 1080)
# Auto flags first: with auto exposure / white balance on, the driver ignores the manual values after them.
PROPS = {"auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "auto_wb": cv2.CAP_PROP_AUTO_WB,
         "exposure": cv2.CAP_PROP_EXPOSURE, "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
         "brightness": cv2.CAP_PROP_BRIGHTNESS, "contrast": cv2.CAP_PROP_CONTRAST,
         "saturation": cv2.CAP_PROP_SATURATION, "sharpness": cv2.CAP_PROP_SHARPNESS,
         "zoom": cv2.CAP_PROP_ZOOM, "pan": cv2.CAP_PROP_PAN, "tilt": cv2.CAP_PROP_TILT}
ZOOM_SEARCH = (0, 10000)   # bounds for finding the driver's zoom range; camera 1 on DSHOW accepts 100..500
ZOOM_SETTLE_S = 3.0        # camera 1's zoom ramps for ~2-3 s after a change; no readings meanwhile
BASELINE_FRAMES = 15
TOLERANCE = 0.01   # read-back may differ from the set value by float noise only


def read_settings(cap):
    return {name: float(cap.get(prop)) for name, prop in PROPS.items()}


def apply_settings(cap, props):
    """Set each saved prop (auto flags first), read it back, warn on mismatch, print the applied zoom.

    Returns the names that didn't read back as set. Props missing from `props` are left alone.
    """
    bad = []
    for name, prop in PROPS.items():
        if name not in props:
            continue
        want = float(props[name])
        cap.set(prop, want)
        got = float(cap.get(prop))
        if abs(got - want) > TOLERANCE:
            bad.append(name)
            print(f"WARNING: camera setting {name}: set {want:g}, driver reads back {got:g}")
    if "zoom" in props:
        print(f"applied zoom {float(cap.get(PROPS['zoom'])):g}")
    return bad


def set_zoom(cap, value):
    """Set CAP_PROP_ZOOM, read it back, warn if the driver didn't take it. Returns the read-back value."""
    ok = cap.set(PROPS["zoom"], float(value))
    got = float(cap.get(PROPS["zoom"]))
    if abs(got - value) > TOLERANCE:
        print(f"WARNING: zoom: asked {value:g}, driver reads back {got:g}" + ("" if ok else " (rejected)"))
    else:
        print(f"zoom {got:g}")
    return got


def _accepts(cap, value):
    """Driver takes this zoom: set() says yes and it reads back as asked (covers rejecting and clamping drivers)."""
    return bool(cap.set(PROPS["zoom"], float(value))) and abs(float(cap.get(PROPS["zoom"])) - value) <= TOLERANCE


def zoom_range(cap):
    """(min, max) zoom the driver accepts, by bisection from the current value; the zoom is put back after.
    OpenCV has no way to ask a UVC camera for its range, so it is found by trying. None if the current
    zoom itself can't be set (no zoom control)."""
    z0 = round(float(cap.get(PROPS["zoom"])))
    if not _accepts(cap, z0):
        return None
    lo, hi = ZOOM_SEARCH

    def edge(good, bad):        # good is accepted, bad is not; bisect to the last accepted value
        while abs(bad - good) > 1:
            mid = (good + bad) // 2
            good, bad = (mid, bad) if _accepts(cap, mid) else (good, mid)
        return good
    zmin = lo if _accepts(cap, lo) else edge(z0, lo)
    zmax = hi if _accepts(cap, hi) else edge(z0, hi)
    cap.set(PROPS["zoom"], float(z0))
    return zmin, zmax


def probe_zoom(cap, rho_of, settle_frames=30):
    """Try min, middle and max zoom; after each, read settle_frames frames and measure rho on the last.
    Prints a table and returns [{asked, read, rho}]. The zoom is left as it was found."""
    z0 = float(cap.get(PROPS["zoom"]))
    rng = zoom_range(cap)
    if rng is None:
        print("zoom: the driver does not accept CAP_PROP_ZOOM on this camera")
        return []
    zmin, zmax = rng
    print(f"zoom range {zmin}..{zmax} (now {z0:g})")
    rows = []
    for v in (zmin, (zmin + zmax) // 2, zmax):
        cap.set(PROPS["zoom"], float(v))
        frame = None
        for _ in range(settle_frames):    # let the lens / ISP settle before measuring
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        rho = rho_of(frame) if frame is not None else None
        rows.append({"asked": v, "read": float(cap.get(PROPS["zoom"])), "rho": rho})
        print(f"  zoom {v:>5}: reads back {rows[-1]['read']:g}, rho " + (f"{rho:.3f} px/mm" if rho else "n/a"))
    cap.set(PROPS["zoom"], z0)
    return rows


def load_camera_json(path):
    path = Path(path) if path else None
    return json.loads(path.read_text()) if path and path.is_file() else {}


def measure_baseline_w(cap, board, path=CAMERA_CONFIG, settle_s=ZOOM_SETTLE_S, frames=BASELINE_FRAMES,
                       clock=time.monotonic):
    """Set zoom 100, let it settle, take the median edge width over `frames` frames, store it in camera.json
    as edge_w_1x (rest of the file kept), and put the zoom back. RigError if no marker edges were measured."""
    from scripts.check_rig import RigError, _find_markers, _gray, edge_width
    z0 = float(cap.get(PROPS["zoom"]))
    try:
        set_zoom(cap, 100)
        deadline = clock() + settle_s
        while clock() < deadline:     # keep reading so the driver's buffer doesn't hand us a stale frame
            cap.read()
        ws = []
        for _ in range(frames):
            ok, f = cap.read()
            if not ok or f is None:
                continue
            gray = _gray(f)
            found = _find_markers(gray)
            w = edge_width(gray, {k: found[k] for k in found if k in board.markers})[0]
            if w is not None:
                ws.append(w)
        if not ws:
            raise RigError("no marker edges measured at zoom 100; is the board in view and lit?")
    finally:
        cap.set(PROPS["zoom"], z0)
    w = float(sorted(ws)[len(ws) // 2])
    data = load_camera_json(path)
    data["edge_w_1x"] = round(w, 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"edge_w_1x = {w:.3f} px (median of {len(ws)} frames at zoom 100) -> {path}")
    return w


def apply_config(cap, path):
    """apply_settings from a camera.json. A missing file is reported, not an error."""
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        print(f"no camera settings at {path.name}; driver defaults (run camera_settings.py save)")
        return []
    data = json.loads(path.read_text())
    props = dict(data["props"])
    if "zoom" in props and not data.get("zoom_explicit"):
        del props["zoom"]
        print(f"camera.json zoom not applied (not set with --zoom); zoom stays at {float(cap.get(PROPS['zoom'])):g}")
    return apply_settings(cap, props)


def save(index=1, size=DEFAULT_SIZE, path=CAMERA_CONFIG, factory=cv2.VideoCapture, zoom=None):
    from scripts.check_rig import open_camera   # lazy: check_rig imports this module
    # settings_path=None: read the camera as it is, don't re-apply an older file first
    cap = open_camera(index, factory, size=size, settings_path=None)
    try:
        if zoom is not None:
            set_zoom(cap, zoom)
        props = read_settings(cap)
        data = {"camera": index, "backend": "DSHOW", "size": list(size), "props": props}
        if zoom is None:
            del props["zoom"]             # read back, not chosen: don't let a later open reset it
        else:
            data["zoom_explicit"] = True  # props["zoom"] is the read-back value of the --zoom asked for
    finally:
        cap.release()
    path = Path(path)
    if "edge_w_1x" in load_camera_json(path):     # measured separately (baseline-w); a re-save keeps it
        data["edge_w_1x"] = load_camera_json(path)["edge_w_1x"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"saved {path}")
    for name, v in data["props"].items():
        print(f"  {name} = {v:g}")
    return data


def main(argv):
    from scripts.check_rig import _size_arg
    ap = argparse.ArgumentParser(prog="camera_settings.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("save", help="read the camera's properties into config/camera.json")
    sp.add_argument("--cam", type=int, default=1)
    sp.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH")
    sp.add_argument("--zoom", type=int, help="set CAP_PROP_ZOOM, store it, and re-apply it on every open")
    sp.add_argument("--out", default=str(CAMERA_CONFIG))
    zp = sub.add_parser("zoom-range", help="find the zoom range, measure rho at min/middle/max")
    zp.add_argument("--cam", type=int, default=1)
    zp.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH")
    zp.add_argument("--config", help="board config (default config/board_paper.json)")
    bp = sub.add_parser("baseline-w", help="measure the marker edge width at zoom 100 into camera.json (edge_w_1x)")
    bp.add_argument("--cam", type=int, default=1)
    bp.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH")
    bp.add_argument("--config", help="board config (default config/board_paper.json)")
    args = ap.parse_args(argv[1:])
    if args.cmd == "save":
        save(index=args.cam, size=args.size, path=args.out, zoom=args.zoom)
        return 0
    from knowforge.board import Board
    from scripts import check_rig
    board = Board.load(args.config or check_rig.DEFAULT_CONFIG)
    if args.cmd == "baseline-w":
        cap = check_rig.open_camera(args.cam, size=args.size)   # the saved exposure etc. apply, as in a real run
        try:
            measure_baseline_w(cap, board)
        except check_rig.RigError as e:
            print(f"FAIL: {e}")
            return 1
        finally:
            cap.release()
        return 0
    cap = check_rig.open_camera(args.cam, size=args.size, settings_path=None)
    try:
        probe_zoom(cap, lambda frame: check_rig.rig_report(frame, board)["rho"])
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
