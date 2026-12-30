"""assemvio/block.py: the terminal block's pose from its green color, and wires assigned to its holes."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from dataclasses import replace

from assemvio.block import Block, BlockPose, assign, find_block
from assemvio.board import Board

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
BLOCK = Block.load(ROOT / "config" / "terminal_block.json")
PX = 6
GREEN = (40, 170, 40)   # BGR; HSV hue 60


BODY = 43.0   # full-depth body, hole-1 end to the latch (config body_length_mm)
DEPTH = 18.0


def block_poly(p0, angle_deg, a0, a1, n0, n1):
    """Board-mm corners of the part of the block between a0..a1 along u and n0..n1 along n (n = 0 is the
    front edge, negative toward the back), for a block whose body front corner at the hole-1 end is p0."""
    a = np.radians(angle_deg)
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    o = np.array(p0, float)
    return [o + a0 * u + n0 * n, o + a1 * u + n0 * n, o + a1 * u + n1 * n, o + a0 * u + n1 * n]


def scene(p0=(64.0, 92.0), angle_deg=0.0, end_piece=4.5, latch=5.0, eaten=0.0, far_extra=0.0, color=GREEN,
          body=BODY):
    """A paper-normalized board (grey 190) at PX px/mm with the block as the camera sees it: a full-depth body
    `body` mm long; at the hole-1 end a partial-depth end piece (`end_piece` mm, the mask sometimes keeps it);
    at the far end a narrow latch tab (`latch` mm). eaten: mm of the body's hole-1 end lost to a dark shadow.
    far_extra: mm of full-depth green stuck on past the body's far end."""
    img = np.full((170 * PX, 170 * PX, 3), 190, np.uint8)
    parts = [(eaten, body + far_extra, -DEPTH, 0.0)]
    if end_piece and not eaten:
        parts.append((-end_piece, 0.0, -9.0, 0.0))
    if latch:
        parts.append((body + far_extra, body + far_extra + latch, -12.0, -8.0))
    for a0, a1, n0, n1 in parts:
        pts = np.array(block_poly(p0, angle_deg, a0, a1, n0, n1)) * PX
        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], color)
    return img


def axes(angle_deg):
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return u, np.array([-u[1], u[0]])


class FindBlockTests(unittest.TestCase):
    def check(self, p0, angle, **kw):
        pose = find_block(scene(p0, angle, **kw), PX, BOARD, BLOCK)
        u, n = axes(angle)
        self.assertIsNotNone(pose)
        self.assertTrue(pose.ok, pose.anchor)
        np.testing.assert_allclose(pose.p0, p0, atol=0.5)
        np.testing.assert_allclose(pose.u, u, atol=0.01)
        np.testing.assert_allclose(pose.n, n, atol=0.01)
        self.assertEqual(pose.length_mm, BLOCK.body_length_mm)
        self.assertAlmostEqual(pose.angle_deg, angle, delta=0.5)
        return pose

    def test_square_to_the_paper(self):
        self.assertEqual(self.check((64.0, 92.0), 0.0).anchor, "both ends")

    def test_turned_and_shifted_like_the_oct_28_false_fail(self):
        self.check((66.0, 93.0), -8.9)
        self.check((60.0, 96.0), 12.0)

    def test_the_end_piece_kept_or_dropped_does_not_move_p0(self):
        # This morning the mask kept part of the dark end piece (53 mm); after the move it dropped it (49-51 mm).
        for end_piece in (0.0, 2.0, 4.5):
            self.check((64.0, 92.0), 0.0, end_piece=end_piece)

    def test_a_shadow_eaten_hole_1_end_anchors_on_the_far_end(self):
        # Oct 29 live bug: the hole-1 end's green stopped ~3.5 mm early; every wire read one hole toward T1.
        pose = self.check((64.0, 92.0), 0.0, eaten=3.5)
        self.assertTrue(pose.anchor.startswith("far end"), pose.anchor)

    def test_a_missing_latch_alone_is_fine(self):
        self.assertEqual(self.check((64.0, 92.0), 0.0, latch=0.0).anchor, "both ends")

    def test_far_end_untrustworthy_and_length_off_is_not_sure(self):
        # Extra full-depth green past the body and no latch to check the far end against: don't guess.
        pose = find_block(scene(far_extra=3.5, latch=0.0), PX, BOARD, BLOCK)
        self.assertFalse(pose.ok)
        self.assertEqual(pose.anchor, "not sure")

    def test_hole_1_is_the_end_nearer_marker_0(self):
        u, _ = axes(0.0)
        pose = self.check((64.0, 92.0), 0.0)
        self.assertGreater((pose.p0 + pose.length_mm * pose.u - pose.p0) @ u, 0)

    def test_no_block(self):
        self.assertIsNone(find_block(scene(color=(190, 190, 190)), PX, BOARD, BLOCK))

    def test_a_green_scrap_too_small_to_be_the_block(self):
        self.assertIsNone(find_block(scene(body=15.0, end_piece=0, latch=0), PX, BOARD, BLOCK))

    def test_works_at_the_gate_resolution(self):
        img = cv2.resize(scene((66.0, 93.0), -8.9), (170 * 2, 170 * 2), interpolation=cv2.INTER_AREA)
        pose = find_block(img, 2, BOARD, BLOCK)
        self.assertTrue(pose.ok, pose.anchor)
        np.testing.assert_allclose(pose.p0, (66.0, 93.0), atol=1.0)
        self.assertEqual(pose.mask.shape, (340, 340))

    def test_str_is_the_logged_pose_and_says_which_end(self):
        pose = find_block(scene((64.0, 92.0), 0.0, eaten=3.5), PX, BOARD, BLOCK)
        self.assertRegex(str(pose), r"block p0 \(6\d\.\d, 9\d\.\d\) mm, angle -?0\.\d deg, body 43\.0 mm, "
                                    r"anchored on far end \(hole-1 end off by -3\.\d mm\)")


class SmallConnectorTests(unittest.TestCase):
    """A 2-hole plug is deeper (18 mm) than it is wide (11 mm), so its long side is not the row of holes."""
    SMALL = replace(BLOCK, holes=2, body_length_mm=11.0, latch_mm=0.0, min_area_mm2=60.0, max_area_mm2=400.0,
                    holes_along="sheet")

    def test_the_row_of_holes_follows_the_sheet_not_the_long_side(self):
        for angle in (0.0, 12.0, -20.0):
            with self.subTest(angle=angle):
                pose = find_block(scene((80.0, 92.0), angle, end_piece=0, latch=0, body=11.0), PX, BOARD, self.SMALL)
                u, n = axes(angle)
                self.assertTrue(pose.ok, pose.anchor_detail)
                np.testing.assert_allclose(pose.p0, (80.0, 92.0), atol=0.5)
                np.testing.assert_allclose(pose.u, u, atol=0.03)
                np.testing.assert_allclose(pose.n, n, atol=0.03)
                self.assertAlmostEqual(pose.depth_mm, DEPTH, delta=0.6)

    def test_the_8_hole_block_still_uses_its_long_side(self):
        self.assertEqual(BLOCK.holes_along, "long")


def pose_at(p0=(59.0, 93.0), angle_deg=0.0):
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return BlockPose(np.array(p0, float), u, np.array([-u[1], u[0]]), BLOCK.body_length_mm, 18.0, angle_deg, None)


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


class EndpointGateTests(unittest.TestCase):
    """P2-7: a wire end is assigned only if its signed normal distance from the block face is in
    [-block_depth_mm, +15.0] mm and its position along u is in [0, body_length_mm + latch_mm]."""

    def at(self, normal_mm, i=3, along_shift=0.0):
        pose = pose_at()
        return assign(hole(pose, i) + pose.n * normal_mm + pose.u * along_shift, pose, BLOCK, reach_mm=15.0)[0]

    def test_rejected_normals(self):
        for d in (-BLOCK.block_depth_mm - 1.0, 15.1):
            self.assertIsNone(self.at(d), d)

    def test_accepted_normals(self):
        # Behind the face but inside the block's depth is still the hole's end (distance 0); front limit 15 mm.
        for d in (-2.1, -10.0, -BLOCK.block_depth_mm + 0.1, 14.9):
            self.assertEqual(self.at(d), "T3", d)

    def test_block_depth_comes_from_the_config(self):
        self.assertEqual(BLOCK.block_depth_mm, 18.0)
        self.assertEqual(BLOCK.block_depth_mm, json.loads((ROOT / "config" / "terminal_block.json").read_text())["block_depth_mm"])

    def test_behind_the_face_distance_is_0(self):
        pose = pose_at()
        slot, _, front = assign(hole(pose, 3) - pose.n * 10, pose, BLOCK, reach_mm=15.0)
        self.assertEqual((slot, front), ("T3", 0.0))

    def test_along_u_outside_the_body_and_latch_is_rejected(self):
        # A wider pitch puts hole 8 past body + latch (43 + 5 mm): the half-pitch test alone would take it.
        from dataclasses import replace
        wide = replace(BLOCK, pitch_mm=6.5)
        pose = pose_at()
        last = pose.p0 + (wide.hole1_mm + 7 * wide.pitch_mm) * pose.u     # 48.76 mm along u
        self.assertGreater(wide.hole1_mm + 7 * wide.pitch_mm, BLOCK.body_length_mm + BLOCK.latch_mm)
        self.assertIsNone(assign(last + pose.n * 5, pose, wide, 15.0)[0])
        inside = pose.p0 + (wide.hole1_mm + 6 * wide.pitch_mm) * pose.u    # 42.26 mm: inside
        self.assertEqual(assign(inside + pose.n * 5, pose, wide, 15.0)[0], "T7")


class RealPhotoTests(unittest.TestCase):
    """Wire ends are the shape check's, recorded from the cached Oct 28 responses (insulation end nearest the block)."""

    def pose(self, name):
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.vision.rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
        _, H_board2img = _fit(_gray(img), BOARD)
        norm, _, _ = normalize_paper(warp_board(img, H_board2img, BOARD, PX), PX)
        return find_block(norm, PX, BOARD, BLOCK)

    def test_baseline_red_t2_blue_t3(self):
        pose = self.pose("01_baseline.png")
        self.assertEqual(assign(np.array([71.3, 100.6]), pose, BLOCK, 15)[0], "T2")
        self.assertEqual(assign(np.array([77.5, 99.6]), pose, BLOCK, 15)[0], "T3")

    def test_oct29_after_the_block_moved_holes_are_not_shifted(self):
        # Live bug, Oct 29: the mask lost the hole-1 end piece (49-51 mm) and every wire read one hole toward
        # T1. Truth read by eye (sockets counted from the hole-1 end). Ends: the shape check's, recorded from the cache.
        cases = {"oct29_144512.png": [((72.5, 123.1), "T2")],                          # red T2 -> T2
                 "oct29_144847.png": [((75.5, 118.4), "T3"), ((82.4, 110.5), "T4")],  # red T3, blue T4
                 "oct29_145116.png": [((77.2, 110.6), "T3"), ((83.3, 110.4), "T4")]}  # mask 4.2 mm short
        for name, ends in cases.items():
            pose = self.pose(name)
            with self.subTest(name=name):
                self.assertTrue(pose.ok, str(pose))
                for end, want in ends:
                    self.assertEqual(assign(np.array(end), pose, BLOCK, 15)[0], want)

    def test_oct29_144703_144845_145611_ends_land_in_the_holes_counted_by_eye(self):
        # Truth by eye, sockets counted from the hole-1 end. Ends: the shape check's, from the cached responses on the
        # original PNGs; the photos here are the same frames as JPEG q90 at full size.
        cases = {"oct29_144703.jpg": [((72.5, 115.1), "T2")],                          # red T2
                 "oct29_144845.jpg": [((75.5, 117.9), "T3"), ((82.3, 110.4), "T4")],  # red T3, blue T4
                 "oct29_145611.jpg": [((77.7, 111.1), "T3"), ((83.3, 110.7), "T4")]}  # red T3 (blurred), blue T4
        for name, ends in cases.items():
            pose = self.pose(name)
            with self.subTest(name=name):
                self.assertTrue(pose.ok, str(pose))
                for end, want in ends:
                    self.assertEqual(assign(np.array(end), pose, BLOCK, 15)[0], want)

    def test_every_recorded_shape_end_lands_in_its_truth_terminal_and_none_is_behind_the_face_by_more_than_1mm(self):
        # P3 fixup: the lowest signed face distance over every recorded real the shape check end is -0.85 mm.
        cases = {"01_baseline.png": [((71.3, 100.6), "T2"), ((77.5, 99.6), "T3")],
                 "oct29_144512.png": [((72.5, 123.1), "T2")],
                 "oct29_144847.png": [((75.5, 118.4), "T3"), ((82.4, 110.5), "T4")],
                 "oct29_145116.png": [((77.2, 110.6), "T3"), ((83.3, 110.4), "T4")],
                 "oct29_144703.jpg": [((72.5, 115.1), "T2")],
                 "oct29_144845.jpg": [((75.5, 117.9), "T3"), ((82.3, 110.4), "T4")],
                 "oct29_145611.jpg": [((77.7, 111.1), "T3"), ((83.3, 110.7), "T4")],
                 "02_block_moved.png": [((76.6, 97.0), "T2"), ((82.0, 96.8), "T3")]}
        for name, ends in cases.items():
            pose = self.pose(name)
            for end, want in ends:
                with self.subTest(name=name, end=end):
                    self.assertEqual(assign(np.array(end), pose, BLOCK, 15)[0], want)
                    self.assertGreater(float((np.array(end) - pose.p0) @ pose.n), -1.0)

    def test_moved_block_red_t2_blue_t3(self):
        # The false FAIL: the block turned -8.9 deg and slid; the paper columns read these ends as T3 and T4.
        pose = self.pose("02_block_moved.png")
        self.assertAlmostEqual(pose.angle_deg, -8.9, delta=1.0)
        self.assertEqual(assign(np.array([76.6, 97.0]), pose, BLOCK, 15)[0], "T2")
        self.assertEqual(assign(np.array([82.0, 96.8]), pose, BLOCK, 15)[0], "T3")


if __name__ == "__main__":
    unittest.main()
