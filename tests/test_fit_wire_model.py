"""scripts/fit_wire_model.py: a layout is never scored by a model that was fitted on it."""
import unittest
from unittest import mock

from assemvio import bayes, hardware
from assemvio.observe import Observation, Seen
from scripts import fit_wire_model as fwm

BLUE, GREEN = "blue wire", "green wire"


def look(part, x):
    o = Observation({"T1": Seen(part, 0.0)}, set(), {"T1": 1.0})
    return o, o, [{"terminal": "T1", "score": 1.0, "x": x}]


class HeldOutTests(unittest.TestCase):
    def setUp(self):
        self.looks = {f"{i:02d}_{k}.png": look(BLUE, [i % 2 + k / 100, 0.1 * (i % 3), 0.5 + 0.01 * (i % 4), 0.1 + 0.01 * i])
                      for i in range(1, 11) for k in range(2)}
        self.truth = {n: {"T1": GREEN if fwm.layout_of(n) % 2 else BLUE} for n in self.looks}

    def test_no_layout_is_in_its_own_fit(self):
        fitted, real = [], bayes.fit

        def spy(examples):
            fitted.append({layout for scenes in examples.values() for layout, _ in scenes})
            return real(examples)
        with mock.patch.object(bayes, "fit", spy):
            fwm.held_out(self.looks, self.truth)
        self.assertEqual(fitted, [set(range(6, 11)), set(range(1, 6))])

    def test_photos_of_a_layout_are_one_scene(self):
        got = fwm.examples(self.looks, self.truth)
        self.assertEqual({c: len(s) for c, s in got.items()}, {GREEN: 5, BLUE: 5})

    def test_every_terminal_of_every_photo_is_counted(self):
        score, _ = fwm.held_out(self.looks, self.truth)
        for c in score.values():
            self.assertEqual(sum(c.values()), len(self.looks) * len(hardware.TERMINALS))


if __name__ == "__main__":
    unittest.main()
