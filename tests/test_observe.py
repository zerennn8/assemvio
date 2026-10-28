import unittest

from knowforge.observe import observe
from tests.synth import IDENTITY, board, det, vertical_in


class ObserveTest(unittest.TestCase):
    def test_masks_map_to_the_right_slots(self):
        obs = observe([vertical_in("T1", "red wire"), vertical_in("T3", "blue wire")], IDENTITY, board())
        self.assertEqual({s: v.part for s, v in obs.occupied.items()}, {"T1": "red wire", "T3": "blue wire"})
        self.assertEqual(obs.occluded, set())

    def test_hand_occludes_slot(self):
        obs = observe([vertical_in("T1", "red wire"), det("hand", 8, 15, 35, 45)], IDENTITY, board())
        self.assertIn("T1", obs.occluded)
        self.assertNotIn("T1", obs.occupied)

    def test_low_confidence_mask_occludes_instead_of_occupying(self):
        d = vertical_in("T2", "red wire")
        d.score = 0.2
        obs = observe([d], IDENTITY, board())
        self.assertEqual(obs.occluded, {"T2"})
        self.assertEqual(obs.occupied, {})

    def test_orientation_horizontal_vs_vertical(self):
        vert = observe([vertical_in("T1", "red wire")], IDENTITY, board()).occupied["T1"]
        horiz = observe([det("red wire", 10, 27, 30, 33)], IDENTITY, board()).occupied["T1"]
        self.assertAlmostEqual(vert.theta_deg, 90, delta=1)
        self.assertTrue(horiz.theta_deg < 1 or horiz.theta_deg > 179)


if __name__ == "__main__":
    unittest.main()
