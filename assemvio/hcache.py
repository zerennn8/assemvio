"""Cached homography: H is solved only when every board marker is in view, and kept while some drop out.

A hand over a marker shouldn't blank the board view. The board is taped down and the camera is fixed, so the
last full solve is still right, unless something moved; that is checked on the next full solve by mapping each
zone corner through the old H and back through the new one. H maps board mm -> image px, as in check_rig.
"""
from collections import namedtuple

import numpy as np

from .geometry import board_to_image, image_to_board

# A zone is 8 x 8 mm; a wire end 1 mm off is still well inside it. More than that and the cached frames were
# observed against a board that wasn't where H said. Builder's call to tune.
MAX_ZONE_SHIFT_MM = 1.0

CachedH = namedtuple("CachedH", "H_board2img cached shift_mm warning")


def _corners(rect):
    x0, y0, x1, y1 = rect
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def zone_shift_mm(board, H_board2img_old, H_board2img_new):
    """(largest shift in board mm, zone or slot id it happens at) between two board mm -> image px homographies.

    Each corner goes board mm -> image px through H_board2img_old, then back to board mm through H_board2img_new; the distance from
    where it started is how far that corner moved. Slots are used when the board has no zones."""
    rects = board.zones or board.slots
    names = [k for k, r in rects.items() for _ in range(4)]
    pts = np.array([c for r in rects.values() for c in _corners(r)], np.float64).reshape(1, -1, 2)
    back = image_to_board(board_to_image(pts, H_board2img_old), np.linalg.inv(H_board2img_new))
    d = np.linalg.norm(back[0] - pts[0], axis=1)
    i = int(np.argmax(d))
    return float(d[i]), names[i]


class HomographyCache:
    def __init__(self, board, max_shift_mm=MAX_ZONE_SHIFT_MM):
        self.board, self.max_shift_mm, self.H_board2img = board, max_shift_mm, None

    def update(self, H_board2img):
        """H_board2img: this frame's full solve, or None when not every marker was found. Returns CachedH.

        None keeps the last H (cached=True; H None if nothing was ever solved). A solve is compared with the
        previous H and becomes the reference either way; a shift over max_shift_mm comes back as a warning."""
        if H_board2img is None:
            return CachedH(self.H_board2img, self.H_board2img is not None, None, None)
        shift, warning = None, None
        if self.H_board2img is not None:
            shift, zone = zone_shift_mm(self.board, self.H_board2img, H_board2img)
            if shift > self.max_shift_mm:
                warning = (f"WARNING: board moved {shift:.1f} mm at {zone} since the cached H "
                           f"(limit {self.max_shift_mm:g} mm); using the new H")
        self.H_board2img = H_board2img
        return CachedH(H_board2img, False, shift, warning)
