"""Point transforms between board mm and image px: the only place cv2.perspectiveTransform is called.

H here maps board mm -> image px, as mentor.find_board, vision.rig._fit and hcache use it
(findHomography(board corners, image corners)). board.estimate_homography returns the opposite direction
(image -> board, for warpPerspective onto the board), so don't pass that H to these functions.
"""
import cv2
import numpy as np


def _apply(pts, H):
    a = np.asarray(pts)
    if a.dtype not in (np.float32, np.float64):   # cv2 takes only these; keep float32 callers float32
        a = a.astype(np.float64)
    return cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(a.shape)


def board_to_image(pts, H):
    """Board mm -> image px. pts: any (..., 2) array; the result has the same shape and float dtype."""
    return _apply(pts, H)


def image_to_board(pts, H):
    """Image px -> board mm, through the inverse of the same H."""
    return _apply(pts, np.linalg.inv(H))
