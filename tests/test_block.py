"""knowforge/block.py: the terminal block's pose from its green color, and wires assigned to its holes."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from knowforge.block import Block, BlockPose, assign, find_block
from knowforge.board import Board

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
BLOCK = Block.load(ROOT / "config" / "terminal_block.json")
PX = 6
GREEN = (40, 170, 40)   # BGR; HSV hue 60


def scene(center=(85.5, 84.0), angle_deg=0.0, size=(53.0, 18.0), color=GREEN):
    """A paper-normalized board (grey 190) at PX px/mm with one filled rotated rectangle on it."""
    img = np.full((170 * PX, 170 * PX, 3), 190, np.uint8)
    box = cv2.boxPoints(((center[0] * PX, center[1] * PX), (size[0] * PX, size[1] * PX), angle_deg))
    cv2.fillPoly(img, [np.round(box).astype(np.int32)], color)
    return img


def expected_p0(center, angle_deg, size=(53.0, 18.0)):
    """Front corner at the hole-1 end: left end (nearer marker 0), front = +90 deg from u in y-down coords."""
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    n = np.array([-u[1], u[0]])
    return np.array(center) - size[0] / 2 * u + size[1] / 2 * n, u, n


class FindBlockTests(unittest.TestCase):
    def check(self, center, angle):
        pose = find_block(scene(center, angle), PX, BOARD, BLOCK)
        p0, u, n = expected_p0(center, angle)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose.p0, p0, atol=0.4)
        np.testing.assert_allclose(pose.u, u, atol=0.01)
        np.testing.assert_allclose(pose.n, n, atol=0.01)
        self.assertAlmostEqual(pose.length_mm, 53.0, delta=0.4)
        self.assertAlmostEqual(pose.angle_deg, angle, delta=0.5)

    def test_square_to_the_paper(self):
        self.check((85.5, 84.0), 0.0)

    def test_turned_and_shifted_like_the_oct_28_false_fail(self):
        self.check((88.0, 78.5), -8.9)
        self.check((80.0, 90.0), 12.0)

    def test_hole_1_is_the_end_nearer_marker_0_whichever_way_the_rectangle_was_fitted(self):
        # minAreaRect may report the same block as (w, h, a) or (h, w, a + 90); the answer must not change.
        self.check((85.5, 84.0), 89.0 - 90.0)
        self.check((85.5, 84.0), -45.0 + 30.0)

    def test_no_block(self):
        self.assertIsNone(find_block(scene(color=(190, 190, 190)), PX, BOARD, BLOCK))

    def test_a_green_scrap_too_small_to_be_the_block(self):
        self.assertIsNone(find_block(scene(size=(20.0, 4.0)), PX, BOARD, BLOCK))

    def test_works_at_the_gate_resolution(self):
        img = cv2.resize(scene((88.0, 78.5), -8.9), (170 * 2, 170 * 2), interpolation=cv2.INTER_AREA)
        pose = find_block(img, 2, BOARD, BLOCK)
        np.testing.assert_allclose(pose.p0, expected_p0((88.0, 78.5), -8.9)[0], atol=1.0)
        self.assertEqual(pose.mask.shape, (340, 340))

    def test_str_is_the_logged_pose(self):
        pose = find_block(scene((85.5, 84.0), 0.0), PX, BOARD, BLOCK)
        self.assertRegex(str(pose), r"block p0 \(59\.\d, 93\.\d\) mm, angle -?0\.\d deg, 53\.\d x 18\.\d mm")


def pose_at(p0=(59.0, 93.0), angle_deg=0.0):
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return BlockPose(np.array(p0, float), u, np.array([-u[1], u[0]]), 53.0, 18.0, angle_deg, None)


def hole(pose, i):
    return pose.p0 + (BLOCK.hole1_mm + (i - 1) * BLOCK.pitch_mm) * pose.u


class AssignTests(unittest.TestCase):
    def test_hole_centers_follow_config(self):
        pose = pose_at()
        np.testing.assert_allclose(pose.hole_center(1, BLOCK), (59.0 + BLOCK.hole1_mm, 93.0))
        np.testing.assert_allclose(pose.hole_center(3, BLOCK), (59.0 + BLOCK.hole1_mm + 2 * BLOCK.pitch_mm, 93.0))

    def test_nearest_hole_along_the_axis(self):
        pose = pose_at()
        for i in (1, 2, 3, 6, 8):
            end = hole(pose, i) + pose.n * 7 + pose.u * 0.4 * BLOCK.pitch_mm
            slot, along, front = assign(end, pose, BLOCK, reach_mm=15)
            self.assertEqual(slot, f"T{i}")
            self.assertAlmostEqual(front, 7.0, places=6)

    def test_turned_block_keeps_its_holes(self):
        pose = pose_at((60.0, 88.0), -8.9)
        end = hole(pose, 2) + pose.n * 7.5
        self.assertEqual(assign(end, pose, BLOCK, reach_mm=15)[0], "T2")

    def test_beyond_reach_is_none(self):
        pose = pose_at()
        slot, _, front = assign(hole(pose, 2) + pose.n * 15.5, pose, BLOCK, reach_mm=15)
        self.assertIsNone(slot)
        self.assertAlmostEqual(front, 15.5, places=6)

    def test_behind_the_front_edge_is_distance_0(self):
        pose = pose_at()
        self.assertEqual(assign(hole(pose, 4) - pose.n * 3, pose, BLOCK, reach_mm=15)[1:][1], 0.0)

    def test_past_either_end_of_the_block_is_none(self):
        pose = pose_at()
        self.assertIsNone(assign(hole(pose, 1) - pose.u * 0.6 * BLOCK.pitch_mm + pose.n * 5, pose, BLOCK, 15)[0])
        last = hole(pose, BLOCK.holes)
        self.assertIsNone(assign(last + pose.u * 0.6 * BLOCK.pitch_mm + pose.n * 5, pose, BLOCK, 15)[0])


class RealPhotoTests(unittest.TestCase):
    """Wire ends are SAM 3.1's, recorded from the cached Oct 28 responses (insulation end nearest the block)."""

    def pose(self, name):
        from knowforge.normalize import normalize_paper, warp_board
        from scripts.check_rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
        _, H = _fit(_gray(img), BOARD)
        norm, _, _ = normalize_paper(warp_board(img, H, BOARD, PX), PX)
        return find_block(norm, PX, BOARD, BLOCK)

    def test_baseline_red_t2_blue_t3(self):
        pose = self.pose("01_baseline.png")
        self.assertEqual(assign(np.array([71.3, 100.6]), pose, BLOCK, 15)[0], "T2")
        self.assertEqual(assign(np.array([77.5, 99.6]), pose, BLOCK, 15)[0], "T3")

    def test_moved_block_red_t2_blue_t3(self):
        # The false FAIL: the block turned -8.9 deg and slid; the paper columns read these ends as T3 and T4.
        pose = self.pose("02_block_moved.png")
        self.assertAlmostEqual(pose.angle_deg, -8.9, delta=1.0)
        self.assertEqual(assign(np.array([76.6, 97.0]), pose, BLOCK, 15)[0], "T2")
        self.assertEqual(assign(np.array([82.0, 96.8]), pose, BLOCK, 15)[0], "T3")


if __name__ == "__main__":
    unittest.main()
