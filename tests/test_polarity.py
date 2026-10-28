"""Polarity: a part's undirected axis (mod 180) can't tell a backwards diode from a right one.
The mark (a diode's band) can: direction = atan2(mark centroid - body centroid), mod 360."""
import unittest

from knowforge.observe import Observation, Seen, observe
from knowforge.plan import Plan
from knowforge.verifier import StepVerifier
from tests.synth import IDENTITY, board, det

# A diode lying flat across T2 (slot x 40..60): body centroid (50, 30). The band sits near one end.
BODY = (40, 26, 60, 34)
BAND_RIGHT = (54, 26, 57, 34)   # centroid (55.5, 30): direction 0
BAND_LEFT = (43, 26, 46, 34)    # centroid (44.5, 30): direction 180


def diode(band=None, band_score=0.9):
    dets = [det("diode", *BODY)]
    if band:
        dets.append(det("diode band", *band, score=band_score))
    return dets


def plan(polarity=0):
    return Plan.from_dict({"steps": [
        {"id": 1, "place": [{"slot": "T2", "part": "diode", "orientation_deg": 0, "polarity_deg": polarity}],
         "verification": "visual"}]}, board())


def seen(direction):
    return Observation({"T2": Seen("diode", 0.0, direction)}, set())


class ObservePolarityTest(unittest.TestCase):
    def test_band_gives_a_directed_angle(self):
        right = observe(diode(BAND_RIGHT), IDENTITY, board()).occupied["T2"]
        left = observe(diode(BAND_LEFT), IDENTITY, board()).occupied["T2"]
        self.assertAlmostEqual(right.direction_deg, 0, delta=1)
        self.assertAlmostEqual(left.direction_deg, 180, delta=1)
        # The undirected axis is the same either way: that is the gap the band closes.
        self.assertAlmostEqual(right.theta_deg % 180, left.theta_deg % 180, delta=1)

    def test_direction_is_mod_360(self):
        # Band below the body centre (board y grows downward): atan2(+, 0) = 90; above it: 270, not -90.
        down = observe([det("diode", 46, 20, 54, 40), det("diode band", 46, 34, 54, 37)], IDENTITY, board())
        up = observe([det("diode", 46, 20, 54, 40), det("diode band", 46, 23, 54, 26)], IDENTITY, board())
        self.assertAlmostEqual(down.occupied["T2"].direction_deg, 90, delta=1)
        self.assertAlmostEqual(up.occupied["T2"].direction_deg, 270, delta=1)

    def test_no_band_seen_means_no_direction(self):
        self.assertIsNone(observe(diode(), IDENTITY, board()).occupied["T2"].direction_deg)

    def test_low_confidence_band_is_ignored(self):
        obs = observe(diode(BAND_RIGHT, band_score=0.2), IDENTITY, board())
        self.assertIsNone(obs.occupied["T2"].direction_deg)

    def test_band_far_from_the_body_is_not_its_mark(self):
        obs = observe([det("diode", *BODY), det("diode band", 72, 26, 75, 34)], IDENTITY, board())
        self.assertIsNone(obs.occupied["T2"].direction_deg)

    def test_band_never_occupies_a_slot_by_itself(self):
        # With zones, the band's top end (55.5, ~27) lands in T2's zone; it must not claim the slot.
        b = board(zones={"T1": [16, 22, 24, 30], "T2": [53, 22, 59, 30], "T3": [76, 22, 84, 30]})
        obs = observe([det("diode band", *BAND_RIGHT)], IDENTITY, b)
        self.assertEqual(obs.occupied, {})

    def test_wires_have_no_direction(self):
        obs = observe([det("red wire", 47, 20, 53, 40)], IDENTITY, board())
        self.assertIsNone(obs.occupied["T2"].direction_deg)


class VerifyPolarityTest(unittest.TestCase):
    def test_plan_keeps_polarity(self):
        self.assertEqual(plan(180).steps[0].place["T2"].polarity_deg, 180)

    def test_backwards_part_fails_on_polarity(self):
        v = StepVerifier(plan(0), 0)
        v.update(seen(180.0))
        verdict = v.update(seen(180.0))
        self.assertEqual(verdict.state, "FAIL")
        self.assertEqual(verdict.errors[0]["kind"], "polarity")
        self.assertEqual((verdict.errors[0]["expected"], verdict.errors[0]["observed"]), (0, 180))

    def test_right_way_round_passes_across_the_360_wrap(self):
        v = StepVerifier(plan(0), 0)
        self.assertEqual([v.update(seen(350.0)).state for _ in range(3)], ["VERIFYING", "VERIFYING", "PASS"])

    def test_band_not_seen_is_unknown_not_pass(self):
        # The plan says which way round; if we can't see the band we can't check it, so we don't guess.
        v = StepVerifier(plan(0), 0)
        states = [v.update(seen(None)).state for _ in range(3)]
        self.assertEqual(states, ["UNKNOWN"] * 3)
        self.assertAlmostEqual(v.odds.get("T2", v.prior), v.prior)   # no evidence either way

    def test_no_polarity_in_plan_means_direction_is_not_checked(self):
        v = StepVerifier(plan(None), 0)
        self.assertEqual([v.update(seen(180.0)).state for _ in range(3)][-1], "PASS")


if __name__ == "__main__":
    unittest.main()
