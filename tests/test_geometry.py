"""assemvio/geometry.py: the one pair of point transforms. H_board2img maps board mm -> image px; image_to_board takes H_img2board."""
import unittest

import cv2
import numpy as np

from assemvio.board import Board, estimate_homography, render_markers
from assemvio.geometry import board_to_image, image_to_board

# a tilted, perspective view of a 170 mm board
H_board2img = cv2.getPerspectiveTransform(np.float32([[0, 0], [170, 0], [170, 170], [0, 170]]),
                                np.float32([[112, 80], [905, 131], [860, 940], [70, 870]]))
H_img2board = np.linalg.inv(H_board2img)


class TestGeometry(unittest.TestCase):
    def test_round_trip_is_identity(self):
        p = np.random.default_rng(0).uniform(-20, 190, (50, 2))
        np.testing.assert_allclose(board_to_image(image_to_board(p, H_img2board), H_board2img), p, atol=1e-6)
        np.testing.assert_allclose(image_to_board(board_to_image(p, H_board2img), H_img2board), p, atol=1e-6)

    def test_board_to_image_is_cv2_with_h(self):
        p = np.array([[0.0, 0.0], [170.0, 170.0]])
        np.testing.assert_allclose(board_to_image(p, H_board2img), [[112, 80], [860, 940]], atol=1e-4)

    def test_shape_and_dtype_follow_the_input(self):
        p32 = np.array([[[10, 20], [30, 40]]], np.float32)   # the (1, N, 2) float32 shape cv2 callers use
        out = board_to_image(p32, H_board2img)
        self.assertEqual((out.shape, out.dtype), (p32.shape, np.float32))
        np.testing.assert_array_equal(out, cv2.perspectiveTransform(p32, H_board2img))
        self.assertEqual(image_to_board([[1, 2]], H_img2board).shape, (1, 2))   # lists and ints work too


    def test_wrong_direction_on_a_known_marker_is_more_than_10_mm_off(self):
        board = Board.load("config/board_paper.json")
        px_per_mm, pad = 3, 60   # white margin: ArUco needs a quiet zone round markers at the page edge
        img = cv2.copyMakeBorder(render_markers(board, px_per_mm), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        H_img2board = estimate_homography(img, board)
        for mid, centre_mm in board.markers.items():
            centre_px = np.array([centre_mm], np.float64) * px_per_mm + pad
            right = image_to_board(centre_px, H_img2board)[0]
            wrong = image_to_board(centre_px, np.linalg.inv(H_img2board))[0]   # an H_board2img passed by mistake
            self.assertLess(np.linalg.norm(right - centre_mm), 0.5, mid)
            self.assertGreater(np.linalg.norm(wrong - centre_mm), 10.0, mid)


if __name__ == "__main__":
    unittest.main()
