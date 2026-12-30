"""Camera capture and camera config (config/camera.json): open, negotiate, apply and save settings.

Moved verbatim from scripts/ in the Assemvio rename; bodies unchanged."""
import argparse
import json
import logging
import queue
import time
from pathlib import Path
import cv2
import threading

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("assemvio.camera")


CAMERA_CONFIG = ROOT / "config" / "camera.json"
DEFAULT_SIZE = (1920, 1080)
# Auto flags first: with auto exposure / white balance on, the driver ignores the manual values after them.
PROPS = {"auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "auto_wb": cv2.CAP_PROP_AUTO_WB,
         "exposure": cv2.CAP_PROP_EXPOSURE, "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
         "brightness": cv2.CAP_PROP_BRIGHTNESS, "contrast": cv2.CAP_PROP_CONTRAST,
         "saturation": cv2.CAP_PROP_SATURATION, "sharpness": cv2.CAP_PROP_SHARPNESS,
         "zoom": cv2.CAP_PROP_ZOOM, "pan": cv2.CAP_PROP_PAN, "tilt": cv2.CAP_PROP_TILT}
ZOOM_SETTLE_S = 3.0        # camera 1's zoom ramps for ~2-3 s after a change; no readings meanwhile
FOCUS_SETTLE_S = 4.0       # for autofocus to find the board before it is locked; a guess, not measured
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


def apply_focus(cap, value):
    """Turn autofocus off and hold the lens at `value`. False, with a warning, if the driver keeps autofocus on.

    On DSHOW, AUTOFOCUS reads back a flag, not what was set: 1 auto, 2 manual, -1 no focus control."""
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, float(value))
    if cap.get(cv2.CAP_PROP_AUTOFOCUS) == 1:
        print("WARNING: autofocus stayed on; turn it off in the camera's own app")
        return False
    got = float(cap.get(cv2.CAP_PROP_FOCUS))
    if abs(got - value) > TOLERANCE:
        print(f"WARNING: focus: set {value:g}, driver reads back {got:g}")
    else:
        print(f"focus locked at {got:g}")
    return True


def lock_focus(cap, settle_s=FOCUS_SETTLE_S, clock=time.monotonic):
    """Let autofocus settle on what is in view (the board, no hands), then hold it there. Returns the focus
    value, or None if the camera has no focus control or won't leave autofocus."""
    if not cap.set(cv2.CAP_PROP_AUTOFOCUS, 1):
        print("no focus control on this camera (fixed focus?): nothing to lock")
        return None
    deadline = clock() + settle_s
    while clock() < deadline:     # autofocus only works while frames are being read
        cap.read()
    value = float(cap.get(cv2.CAP_PROP_FOCUS))
    return value if apply_focus(cap, value) else None


def load_camera_json(path):
    path = Path(path) if path else None
    return json.loads(path.read_text()) if path and path.is_file() else {}


def measure_baseline_w(cap, board, path=CAMERA_CONFIG, settle_s=ZOOM_SETTLE_S, frames=BASELINE_FRAMES,
                       clock=time.monotonic):
    """Set zoom 100, let it settle, take the median edge width over `frames` frames, store it in camera.json
    as edge_w_1x (rest of the file kept), and put the zoom back. RigError if no marker edges were measured."""
    from assemvio.vision.rig import _find_markers, _gray, edge_width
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
    bad = apply_settings(cap, props)
    if "focus" in data and not apply_focus(cap, data["focus"]):
        bad.append("focus")
    return bad


def save(index=1, size=DEFAULT_SIZE, path=CAMERA_CONFIG, factory=cv2.VideoCapture, zoom=None, focus_lock=False,
         clock=time.monotonic):
    # settings_path=None: read the camera as it is, don't re-apply an older file first
    cap = open_camera(index, factory, size=size, settings_path=None)
    try:
        if zoom is not None:
            set_zoom(cap, zoom)
        focus = lock_focus(cap, clock=clock) if focus_lock else None
        props = read_settings(cap)
        data = {"camera": index, "backend": "DSHOW", "size": list(size), "props": props}
        if zoom is None:
            del props["zoom"]             # read back, not chosen: don't let a later open reset it
        else:
            data["zoom_explicit"] = True  # props["zoom"] is the read-back value of the --zoom asked for
        if focus is not None:
            data["focus"] = focus
    finally:
        cap.release()
    path = Path(path)
    if "focus" in load_camera_json(path) and not focus_lock:
        print("the old focus lock is not kept; add --lock-focus to lock this camera's focus")
    if "edge_w_1x" in load_camera_json(path):     # measured separately (baseline-w); a re-save keeps it
        data["edge_w_1x"] = load_camera_json(path)["edge_w_1x"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"saved {path}")
    for name, v in data["props"].items():
        print(f"  {name} = {v:g}")
    return data
MIN_ROWS = 1080                # fewest rows accepted; the real requirement is rho
OPEN_TIMEOUT_S = 10.0        # per backend, open + first reads; measured 6 s on camera 1 (5 s cut off a working open)


class RigError(Exception):
    pass


BACKENDS = (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF))


def _fourcc_str(cap):
    try:
        v = int(cap.get(cv2.CAP_PROP_FOURCC))
        s = v.to_bytes(4, "little").decode("latin1") if v > 0 else ""
    except (OverflowError, ValueError):
        s = ""
    return s if s.isprintable() and s.strip() else "?"


def _negotiate_blocking(index, factory, name, backend, abandoned, size, set_fourcc):
    """Open one backend, set MJPG before AND after width/height (many UVC cameras only offer their big modes in
    MJPG, and some drop it when the size changes; skipped when set_fourcc is False), ask for `size` and read what is really delivered. (cap or None, info); info["size"] None if no frames.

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
        if set_fourcc:   # again: the J1702C webcam goes back to YUY2 when the size is set, 5 fps at 1080p instead of 30
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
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


READ_TIMEOUT_S = 5.0     # a read that takes longer than this is a hung driver, not a slow frame
READ_TRIES = 3           # failed reads in a row that mean the camera is gone (one can be a hiccup)
REOPEN_EVERY_S = 2.0     # pause between attempts to reopen a lost camera
LOST_WAIT_S = 0.03       # how long read() waits while lost, so the caller's loop doesn't spin


class _Reader:
    """Owns one open capture. Reads run on its thread, so a read that hangs in the driver can be given up on,
    and whatever happens the capture is released there, once the driver lets go."""

    def __init__(self, cap):
        self.cap, self._ask, self._got = cap, queue.SimpleQueue(), queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name="assemvio-camera", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while self._ask.get():
                try:
                    got = self.cap.read()
                except Exception as e:
                    log.info("camera read failed: %s: %s", type(e).__name__, e)
                    got = (False, None)
                self._got.put(got)
        finally:
            self.cap.release()

    def read(self, timeout_s):
        """(ok, frame), or None if the driver hung. After None this reader must be closed, not read again."""
        self._ask.put(True)
        try:
            return self._got.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def close(self, wait_s=0.0):
        self._ask.put(False)
        self._thread.join(wait_s)


class LiveCamera:
    """An open capture that comes back after it drops out. read/set/get/release as cv2.VideoCapture's.

    When the camera stops delivering (unplugged, or its driver hangs), read() returns (False, None), `lost` is
    True, and a background thread calls reopen() every retry_s until it returns a capture; read() then delivers
    from that one. reopen should be open_camera, so exposure, zoom and size are applied again. Except for the
    one read that finds a hang (read_timeout_s), read() never blocks on a lost camera, so the window stays alive.
    Call it from one thread."""

    def __init__(self, cap, reopen, read_timeout_s=READ_TIMEOUT_S, retry_s=REOPEN_EVERY_S, lost_wait_s=LOST_WAIT_S):
        self._reopen, self.read_timeout_s, self.retry_s, self.lost_wait_s = reopen, read_timeout_s, retry_s, lost_wait_s
        self._lock, self._closed, self._opened = threading.Lock(), threading.Event(), queue.SimpleQueue()
        self._reader = _Reader(cap)

    @property
    def lost(self):
        return self._reader is None

    def read(self):
        if self._reader is None:
            try:
                self._reader = _Reader(self._opened.get(timeout=self.lost_wait_s))
            except queue.Empty:
                return False, None
            log.info("camera is back")
        for _ in range(READ_TRIES):
            got = self._reader.read(self.read_timeout_s)
            if got is None:
                break
            ok, frame = got
            if ok and frame is not None:
                return True, frame
        log.info("camera %s; reopening", "read hung" if got is None else "stopped delivering frames")
        reader, self._reader = self._reader, None
        threading.Thread(target=self._reopen_until_open, args=(reader,), name="assemvio-reopen", daemon=True).start()
        return False, None

    def _reopen_until_open(self, reader):
        reader.close(wait_s=self.read_timeout_s)   # let go of the old capture first; a hung one is left behind
        while not self._closed.is_set():
            try:
                cap = self._reopen()
            except Exception as e:   # RigError (not there yet), or whatever a half-plugged driver throws
                log.info("camera not back yet: %s", e)
                self._closed.wait(self.retry_s)
                continue
            with self._lock:   # against release(): the capture is handed over or released, never dropped
                if not self._closed.is_set():
                    self._opened.put(cap)
                    return
            cap.release()

    def set(self, prop, value):
        return self._reader.cap.set(prop, value) if self._reader is not None else False

    def get(self, prop):
        return self._reader.cap.get(prop) if self._reader is not None else 0.0

    def release(self):
        with self._lock:
            self._closed.set()
        if self._reader is not None:
            self._reader.close(wait_s=2.0)
        while not self._opened.empty():
            self._opened.get().release()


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


def _size_arg(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"{text!r} is not WxH, e.g. 1920x1080")
