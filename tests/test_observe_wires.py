"""Wire-safe observation: a wire sits where its end is inserted, not wherever its body happens to cross."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import Board
from assemvio.observe import classify_color, observe
from tests.synth import H_MM, IDENTITY, W, board, det

# Small insertion zones near the top of each slot (slots are 20 x 20 mm; see tests/synth.py).
ZONES = {"T1": [16, 22, 24, 30], "T2": [46, 22, 54, 30], "T3": [76, 22, 84, 30]}
CONFIG = Path(__file__).resolve().parent.parent / "config" / "board.json"

BGR = {"red": (0, 0, 220), "black": (20, 20, 20), "blue": (220, 60, 0),
       "green": (0, 200, 0), "yellow": (0, 220, 220)}


def painted(d, bgr):
    """A frame where the detection's mask pixels have one color on a white background."""
    frame = np.full((H_MM, W, 3), 255, np.uint8)
    frame[d.mask] = bgr
    return frame


class ZoneTest(unittest.TestCase):
    def test_board_json_keeps_slots_and_adds_zones(self):
        b = Board.load(CONFIG)
        self.assertTrue(b.slots)
        self.assertEqual(set(b.zones), set(b.slots))
        with open(CONFIG) as f:
            d = json.load(f)
        d.pop("zones")
        self.assertEqual(Board.from_dict(d).zones, {})   # boards without zones still load

    def test_wire_crossing_t2_on_its_way_to_t1_counts_only_t1(self):
        # 8 mm thick, inserted at T1 (end at x=20), body runs right across T2 and T3 to a free end.
        wire = det("red wire", 20, 22, 98, 30)
        self.assertGreaterEqual(wire.mask[20:40, 40:60].mean(), 0.3)   # old rule would count T2
        obs = observe([wire], IDENTITY, board(ZONES))
        self.assertEqual(set(obs.occupied), {"T1"})

    def test_thin_wire_tip_still_counts(self):
        # 2 mm wide, coming up from the bottom edge, tip inside T1's zone. Slot overlap is ~8%.
        wire = det("red wire", 19, 24, 21, 60)
        self.assertLess(wire.mask[20:40, 10:30].mean(), 0.3)
        obs = observe([wire], IDENTITY, board(ZONES))
        self.assertEqual(set(obs.occupied), {"T1"})
        self.assertAlmostEqual(obs.occupied["T1"].theta_deg, 90, delta=1)

    def test_wire_with_no_end_in_a_zone_counts_nowhere(self):
        obs = observe([det("red wire", 10, 45, 90, 48)], IDENTITY, board(ZONES))
        self.assertEqual(obs.occupied, {})

    def test_hand_still_occludes_with_zones(self):
        obs = observe([det("red wire", 19, 24, 21, 60), det("hand", 8, 15, 35, 45)], IDENTITY, board(ZONES))
        self.assertIn("T1", obs.occluded)
        self.assertNotIn("T1", obs.occupied)


class ColorTest(unittest.TestCase):
    def test_colors_classify(self):
        for name, bgr in BGR.items():
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
            self.assertEqual(classify_color(hsv), name, f"{bgr} -> {hsv}")

    def test_red_starts_at_hue_165(self):
        # Builder, Oct 29: the live run's red insulation read hue 168-169 under the lamp (the shape check's T2 mask came back
        # as an uncoloured "wire"). Red now wraps from 165 through 0 to 10.
        for h in (165, 168, 169, 175, 0, 9):
            self.assertEqual(classify_color(np.array([h, 110, 150])), "red", h)
        self.assertIsNone(classify_color(np.array([160, 110, 150])))   # magenta stays unclassified

    def test_white_or_grey_is_not_a_color(self):
        self.assertIsNone(classify_color(np.array([0, 10, 200])))

    def test_mask_color_overrides_text_label(self):
        for name, bgr in BGR.items():
            wire = det("blue wire", 19, 24, 21, 60)   # the shape check said blue; the pixels say otherwise
            obs = observe([wire], IDENTITY, board(ZONES), frame=painted(wire, bgr))
            self.assertEqual(obs.occupied["T1"].part, f"{name} wire")

    def test_unclassifiable_color_keeps_label(self):
        wire = det("blue wire", 19, 24, 21, 60)
        obs = observe([wire], IDENTITY, board(ZONES), frame=painted(wire, (200, 200, 200)))
        self.assertEqual(obs.occupied["T1"].part, "blue wire")


if __name__ == "__main__":
    unittest.main()
