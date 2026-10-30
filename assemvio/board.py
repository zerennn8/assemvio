"""Board geometry: ArUco markers at known positions -> homography from image pixels to board mm."""
import json
from dataclasses import dataclass, field
import numpy as np
import cv2

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT)


@dataclass
class Board:
    width_mm: int
    height_mm: int
    marker_size_mm: float
    markers: dict  # marker id -> (center x, center y) in mm
    slots: dict    # slot id -> (x0, y0, x1, y1) in mm
    # slot id -> small (x0, y0, x1, y1) rect at the insertion point. Optional: when set, a wire occupies
    # a slot only if one of its ends is inside that slot's zone (see observe.py).
    zones: dict = field(default_factory=dict)
    # Printed-board extras (all optional; board.json has none). ruler: {"from", "to", "length_mm", "tol_mm"}
    # in board mm, read by scripts/check_rig.py. strip_body / battery_park: (x0, y0, x1, y1) mm.
    # polarity: slot id -> label such as "+ (red lead)".
    ruler: dict = None
    strip_body: tuple = None
    battery_park: tuple = None
    polarity: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d):
        zones = {k: tuple(v) for k, v in d.get("zones", {}).items()}
        unknown = set(zones) - set(d["slots"])
        if unknown:
            raise ValueError(f"zones for unknown slots: {sorted(unknown)}")
        return cls(int(d["width_mm"]), int(d["height_mm"]), float(d["marker_size_mm"]),
                   {int(k): tuple(v) for k, v in d["markers"].items()},
                   {k: tuple(v) for k, v in d["slots"].items()}, zones,
                   ruler=d.get("ruler"),
                   strip_body=tuple(d["strip_body"]) if "strip_body" in d else None,
                   battery_park=tuple(d["battery_park"]) if "battery_park" in d else None,
                   polarity=dict(d.get("polarity", {})))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def marker_corners(self, marker_id):
        """Corners in board mm, in ArUco order: top-left, top-right, bottom-right, bottom-left."""
        cx, cy = self.markers[marker_id]
        s = self.marker_size_mm / 2
        return np.array([[cx - s, cy - s], [cx + s, cy - s],
                         [cx + s, cy + s], [cx - s, cy + s]], np.float32)


def render_markers(board, px_per_mm):
    """Draw the board's markers on a white canvas (for printing a layout, or synthetic tests)."""
    canvas = np.full((board.height_mm * px_per_mm, board.width_mm * px_per_mm), 255, np.uint8)
    size = int(round(board.marker_size_mm * px_per_mm))
    for mid in board.markers:
        x0, y0 = np.round(board.marker_corners(mid)[0] * px_per_mm).astype(int)
        canvas[y0:y0 + size, x0:x0 + size] = cv2.aruco.generateImageMarker(_dictionary(), mid, size)
    return canvas


def estimate_homography(image, board, min_markers=2):
    """3x3 H_img2board mapping image pixels -> board mm, or None if too few known markers are visible."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary()).detectMarkers(gray)
    if ids is None:
        return None
    img_pts, board_pts = [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in board.markers:
            img_pts.append(c.reshape(4, 2))
            board_pts.append(board.marker_corners(int(i)))
    if len(img_pts) < min_markers:
        return None
    H_img2board, _ = cv2.findHomography(np.concatenate(img_pts), np.concatenate(board_pts), cv2.RANSAC, 3.0)
    return H_img2board
