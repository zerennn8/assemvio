"""Saved camera frames: YYYYMMDD-HHMMSS-<6 random hex>-s<step>.png, never overwriting an existing file.

The random part keeps two saves in the same second apart; the file is opened with "xb" (create only), so a
clash picks a new name instead of replacing a frame.
"""
import secrets
import time
from pathlib import Path

import cv2


def save_capture(directory, frame, step, tries=20):
    """Write `frame` (BGR) as a new PNG in `directory`; returns its path."""
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("could not encode the frame as PNG")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        path = directory / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}-s{step}.png"
        try:
            with open(path, "xb") as f:
                f.write(buf.tobytes())
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"no free capture name in {directory} after {tries} tries")
