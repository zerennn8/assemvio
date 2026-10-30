"""assemvio/geometry.py: the one pair of point transforms. H maps board mm -> image px."""
import unittest

import cv2
import numpy as np

from assemvio.geometry import board_to_image, image_to_board

# a tilted, perspective view of a 170 mm board
H = cv2.getPerspectiveTransform(np.float32([[0, 0], [170, 0], [170, 170], [0, 170]]),
                                np.float32([[112, 80], [905, 131], [860, 940], [70, 870]]))


class TestGeometry(unittest.TestCase):
    def test_round_trip_is_identity(self):
        p = np.random.default_rng(0).uniform(-20, 190, (50, 2))
        np.testing.assert_allclose(board_to_image(image_to_board(p, H), H), p, atol=1e-6)
        np.testing.assert_allclose(image_to_board(board_to_image(p, H), H), p, atol=1e-6)

    def test_board_to_image_is_cv2_with_h(self):
        p = np.array([[0.0, 0.0], [170.0, 170.0]])
        np.testing.assert_allclose(board_to_image(p, H), [[112, 80], [860, 940]], atol=1e-4)

    def test_shape_and_dtype_follow_the_input(self):
        p32 = np.array([[[10, 20], [30, 40]]], np.float32)   # the (1, N, 2) float32 shape cv2 callers use
        out = board_to_image(p32, H)
        self.assertEqual((out.shape, out.dtype), (p32.shape, np.float32))
        np.testing.assert_array_equal(out, cv2.perspectiveTransform(p32, H))
        self.assertEqual(image_to_board([[1, 2]], H).shape, (1, 2))   # lists and ints work too


if __name__ == "__main__":
    unittest.main()
