import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board, estimate_homography, render_markers

CONFIG = Path(__file__).resolve().parent.parent / "config" / "board.json"


def apply(H_img2board, pt):
    x, y, w = H_img2board @ np.array([pt[0], pt[1], 1.0])
    return np.array([x / w, y / w])


class BoardTest(unittest.TestCase):
    def setUp(self):
        self.board = Board.load(CONFIG)

    def test_homography_recovers_board_mm_on_tilted_view(self):
        px = 3
        flat = render_markers(self.board, px)
        h, w = flat.shape
        # A known perspective warp stands in for a camera looking at the board off-axis.
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[60, 40], [w - 30, 10], [w + 20, h - 20], [20, h + 30]])
        P = cv2.getPerspectiveTransform(src, dst)
        view = cv2.warpPerspective(flat, P, (w + 80, h + 80), borderValue=255)
        H_img2board = estimate_homography(view, self.board)
        self.assertIsNotNone(H_img2board)
        for mm in [(80, 100), (150, 50), (240, 160)]:
            img_pt = apply(P, np.array(mm, float) * px)   # where that board point lands in the image
            got = apply(H_img2board, img_pt)
            self.assertLess(np.linalg.norm(got - mm), 1.0, f"{mm} -> {got}")

    def test_no_markers_returns_none(self):
        self.assertIsNone(estimate_homography(np.full((400, 600), 255, np.uint8), self.board))


if __name__ == "__main__":
    unittest.main()
