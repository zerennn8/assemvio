"""Synthetic scenes for tests: a small board drawn at 1 px = 1 mm, so H_img2board is the identity."""
import numpy as np

from assemvio.board import Board
from assemvio.observe import Detection

W, H_MM = 100, 60
IDENTITY = np.eye(3)


def board(zones=None):
    d = {"width_mm": W, "height_mm": H_MM, "marker_size_mm": 10, "markers": {},
         "slots": {"T1": [10, 20, 30, 40], "T2": [40, 20, 60, 40], "T3": [70, 20, 90, 40]}}
    if zones is not None:
        d["zones"] = zones
    return Board.from_dict(d)


def rect_mask(x0, y0, x1, y1):
    m = np.zeros((H_MM, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def det(label, x0, y0, x1, y1, score=0.9):
    return Detection(label, rect_mask(x0, y0, x1, y1), score)


def vertical_in(slot, label):
    """A wire standing upright, filling most of the slot (theta = 90)."""
    x0, y0, x1, y1 = board().slots[slot]
    cx = (x0 + x1) // 2
    return det(label, cx - 3, y0, cx + 3, y1)
