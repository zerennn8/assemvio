"""check_rig: camera px per board mm (rho) measured on the printed ruler, read from the config."""
import unittest

import cv2
import numpy as np

from assemvio.board import Board
from assemvio.camera import RigError
from assemvio.vision.rig import rig_rho
from assemvio.vision.markers import DPI
from assemvio.vision.paper_board import BOARD_ORIGIN_MM, board_dict, build_page

PX_PER_MM = DPI / 25.4
# A tilted, shrunk "camera view" of the page: ~0.5 scale, 3 degrees of roll, mild perspective.
WARP = np.array([[0.49, 0.026, 60.0], [-0.026, 0.49, 40.0], [2e-5, 1.5e-5, 1.0]])


def warped_page():
    page, _ = build_page()
    return cv2.warpPerspective(page, WARP, (1400, 1700), borderValue=255)


def board_px(x_mm, y_mm):
    """Where a board-mm point lands in the warped image (independent of the code under test)."""
    p = WARP @ np.array([(BOARD_ORIGIN_MM[0] + x_mm) * PX_PER_MM, (BOARD_ORIGIN_MM[1] + y_mm) * PX_PER_MM, 1.0])
    return p[:2] / p[2]


class RigRhoTest(unittest.TestCase):
    def test_rho_from_a_warped_image_with_a_100_mm_ruler(self):
        board = Board.from_dict(board_dict())
        want = np.linalg.norm(board_px(135, 125) - board_px(35, 125)) / 100   # px per mm along the ruler
        self.assertAlmostEqual(rig_rho(warped_page(), board), want, delta=0.01 * want)

    def test_ruler_length_comes_from_the_config(self):
        d = board_dict()
        d["ruler"] = {"from": [35, 125], "to": [85, 125], "length_mm": 50, "tol_mm": 1}
        want = np.linalg.norm(board_px(85, 125) - board_px(35, 125)) / 50
        self.assertAlmostEqual(rig_rho(warped_page(), Board.from_dict(d)), want, delta=0.01 * want)

    def test_missing_ruler_in_config_fails(self):
        d = board_dict()
        del d["ruler"]
        with self.assertRaisesRegex(RigError, "ruler"):
            rig_rho(warped_page(), Board.from_dict(d))

    def test_a_marker_out_of_view_fails(self):
        img = warped_page()
        x, y = board_px(15, 155)                      # blank marker 3
        cv2.circle(img, (round(x), round(y)), 120, 255, -1)
        with self.assertRaisesRegex(RigError, "marker"):
            rig_rho(img, Board.from_dict(board_dict()))

    def test_blank_image_fails(self):
        with self.assertRaisesRegex(RigError, "marker"):
            rig_rho(np.full((800, 600), 255, np.uint8), Board.from_dict(board_dict()))

    def test_ruler_disagreeing_with_its_length_fails(self):
        d = board_dict()
        d["ruler"]["to"] = [140, 125]                 # 105 mm between the points, config says 100 +- 1
        with self.assertRaisesRegex(RigError, "ruler"):
            rig_rho(warped_page(), Board.from_dict(d))


if __name__ == "__main__":
    unittest.main()
