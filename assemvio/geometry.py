"""Point transforms between board mm and image px: the only place cv2.perspectiveTransform is called.

Every homography is named by its direction, never bare H:
  H_board2img maps board mm -> image px (mentor.find_board, vision.rig._fit, hcache: findHomography(board, image)).
  H_img2board maps image px -> board mm (board.estimate_homography, for warpPerspective onto the board).
One is the inverse of the other; pass the one the function names.
"""
import cv2
import numpy as np


def _apply(pts, M):
    a = np.asarray(pts)
    if a.dtype not in (np.float32, np.float64):   # cv2 takes only these; keep float32 callers float32
        a = a.astype(np.float64)
    return cv2.perspectiveTransform(a.reshape(-1, 1, 2), M).reshape(a.shape)


def board_to_image(pts, H_board2img):
    """Board mm -> image px. pts: any (..., 2) array; the result has the same shape and float dtype."""
    return _apply(pts, H_board2img)


def image_to_board(pts, H_img2board):
    """Image px -> board mm. To go back through an H_board2img, pass np.linalg.inv(H_board2img)."""
    return _apply(pts, H_img2board)
