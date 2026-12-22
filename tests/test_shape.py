"""assemvio/shape.py: plugged leads found by their edges, on the committed photos and on drawn boards."""
import contextlib
import io
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio import hardware, shape
from assemvio.block import Block, BlockPose
from assemvio.board import Board
from assemvio.vision.photo import perceive
from scripts import score_frames

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "test_photos"
BLOCK, PX = Block.load(), 6
RED, BLUE, GREEN, BLACK = (40, 40, 190), (150, 70, 30), (60, 150, 60), (35, 35, 35)
POSE = BlockPose(np.array([60.0, 90.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 43.0, 18.0, 0.0, None)


def paper():
    return np.full((170 * PX, 170 * PX, 3), 190, np.uint8)


def line(img, points, colour, width_mm):
    pts = np.round(np.array(points, float) * PX).astype(np.int32)
    cv2.polylines(img, [pts], False, colour, round(width_mm * PX), cv2.LINE_AA)


def lead(img, hole, colour, start=0.0, slant=0.0):
    """A black plug from `start` mm in front of the face, 8 mm long, then insulation."""
    x, y = POSE.hole_center(hole, BLOCK)
    line(img, [(x, y + start), (x + slant * 8, y + start + 8)], BLACK, 2.3)
    line(img, [(x + slant * 8, y + start + 8), (x + slant * 30, y + start + 30)], colour, 1.3)


def seen(img):
    blurred = cv2.GaussianBlur(img, (0, 0), 1.5)
    return {w["terminal"]: w["part"] for w in shape.find_wires(blurred, POSE, BLOCK, PX)
            if w["score"] >= hardware.SHAPE_MIN_SCORE}


class CommittedPhotoTests(unittest.TestCase):
    def test_every_terminal_of_every_labelled_photo_is_right(self):
        for name, outcome in score_frames.score_committed(reading=score_frames.shape_reading).items():
            with self.subTest(name):
                self.assertEqual(set(outcome.values()), {"correct"}, outcome)

    def test_the_two_photos_colour_misreads(self):
        """A brown shadow beside the plug makes colour say T2. This check must say T3, or a wrong build could pass."""
        board = Board.load(ROOT / "config" / "board_paper.json")
        for name in ("oct29_144845.jpg", "oct29_145611.jpg"):
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()):
                obs, *_ = perceive(cv2.imread(str(PHOTOS / name)), board, block=BLOCK)
                self.assertEqual({s: o.part for s, o in obs.occupied.items()}, {"T3": "red wire", "T4": "blue wire"})
                self.assertTrue(all(score >= hardware.SHAPE_MIN_SCORE for score in obs.scores.values()))

    def test_yellow_wires(self):
        board = Board.load(ROOT / "config" / "board_paper.json")
        for name, slot in (("nov1_234824_yellow_t8.jpg", "T8"), ("nov1_235050_yellow_t7.jpg", "T7"),
                           ("nov1_235101_yellow_t8.jpg", "T8")):
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()):
                obs, *_ = perceive(cv2.imread(str(PHOTOS / name)), board, block=BLOCK)
                self.assertEqual(obs.occupied[slot].part, "yellow wire")


class DrawnBoardTests(unittest.TestCase):
    def test_an_empty_board_has_no_wires(self):
        self.assertEqual(seen(paper()), {})

    def test_neighbouring_leads_are_told_apart(self):
        img = paper()
        lead(img, 3, RED)
        lead(img, 4, BLUE)
        self.assertEqual(seen(img), {"T3": "red wire", "T4": "blue wire"})

    def test_a_slanted_lead_is_placed_by_where_it_meets_the_block(self):
        img = paper()
        lead(img, 2, RED, slant=0.4)
        self.assertEqual(seen(img), {"T2": "red wire"})

    def test_the_strip_is_measured_at_its_centre(self):
        for hole in (2, 5):
            for width, colour in ((1.3, RED), (2.3, BLACK)):
                with self.subTest(hole=hole, width=width):
                    img = paper()
                    x, y = POSE.hole_center(hole, BLOCK)
                    line(img, [(x, y), (x, y + 30)], colour, width)
                    wire, = shape.find_wires(cv2.GaussianBlur(img, (0, 0), 1.5), POSE, BLOCK, PX)
                    self.assertAlmostEqual(wire["end_mm"][0], x, delta=0.3)

    def test_a_wire_at_the_end_of_the_block_may_bend_outwards(self):
        for hole, slant in ((1, -0.6), (8, 0.6)):
            with self.subTest(hole=hole):
                img = paper()
                lead(img, hole, RED, slant=slant)
                self.assertEqual(seen(img), {f"T{hole}": "red wire"})

    def test_a_double_image_of_one_wire_is_one_wire(self):
        img = paper()
        x, y = POSE.hole_center(3, BLOCK)
        line(img, [(x, y), (x, y + 30)], RED, 1.3)
        line(img, [(x - 2.5, y), (x - 2.5, y + 30)], (140, 140, 165), 1.3)
        wires = shape.find_wires(cv2.GaussianBlur(img, (0, 0), 1.5), POSE, BLOCK, PX)
        self.assertEqual([w["terminal"] for w in wires], ["T3"])

    def test_a_green_wire_is_seen(self):
        img = paper()
        lead(img, 5, GREEN)
        self.assertEqual(seen(img), {"T5": "green wire"})

    def test_a_lead_lying_in_front_of_the_block_is_not_plugged_in(self):
        img = paper()
        lead(img, 4, RED, start=4.0)
        self.assertEqual(seen(img), {})

    def test_a_soft_shadow_is_not_a_wire(self):
        img = paper()
        x, y = POSE.hole_center(4, BLOCK)
        line(img, [(x, y), (x, y + 30)], (90, 100, 120), 2.3)
        self.assertEqual(seen(cv2.GaussianBlur(img, (0, 0), 2.5 * PX)), {})

    def test_print_in_front_of_the_block_is_not_a_wire(self):
        img = paper()
        cv2.putText(img, "T1 (red lead)", (62 * PX, 97 * PX), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2, cv2.LINE_AA)
        self.assertEqual(seen(img), {})

    def test_a_lead_on_the_line_between_two_holes_is_not_sure(self):
        img = paper()
        a, b = POSE.hole_center(3, BLOCK), POSE.hole_center(4, BLOCK)
        x, y = (a + b) / 2
        line(img, [(x, y), (x, y + 30)], RED, 1.8)
        wires = shape.find_wires(cv2.GaussianBlur(img, (0, 0), 1.5), POSE, BLOCK, PX)
        self.assertEqual(len(wires), 1)
        self.assertLess(wires[0]["score"], hardware.SHAPE_MIN_SCORE)


if __name__ == "__main__":
    unittest.main()
