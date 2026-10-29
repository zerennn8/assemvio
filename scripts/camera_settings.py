"""Save and re-apply the camera's UVC settings, so every capture run sees the same image.

    python scripts/camera_settings.py save [--cam 1] [--size 1920x1080] [--out config/camera.json]

`save` opens the camera (DSHOW), reads every property below as the driver has it now (set them first in
the camera's own app, or Windows' camera settings) and writes config/camera.json. Capture code calls
apply_settings() right after opening: it sets each saved value, reads it back, and warns if the driver
didn't take it (UVC drivers silently ignore values they dislike, and auto modes override manual ones).
"""
import argparse
import json
import sys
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


def apply_config(cap, path):
    """apply_settings from a camera.json. A missing file is reported, not an error."""
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        print(f"no camera settings at {path.name}; driver defaults (run camera_settings.py save)")
        return []
    return apply_settings(cap, json.loads(path.read_text())["props"])


def save(index=1, size=DEFAULT_SIZE, path=CAMERA_CONFIG, factory=cv2.VideoCapture):
    from scripts.check_rig import open_camera   # lazy: check_rig imports this module
    # settings_path=None: read the camera as it is, don't re-apply an older file first
    cap = open_camera(index, factory, size=size, settings_path=None)
    try:
        data = {"camera": index, "backend": "DSHOW", "size": list(size), "props": read_settings(cap)}
    finally:
        cap.release()
    path = Path(path)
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
    sp.add_argument("--out", default=str(CAMERA_CONFIG))
    args = ap.parse_args(argv[1:])
    save(index=args.cam, size=args.size, path=args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
