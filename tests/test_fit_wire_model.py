"""scripts/fit_wire_model.py: a layout is never scored by a model that was fitted on it."""
import unittest
from unittest import mock

from assemvio import bayes, hardware
from assemvio.observe import Observation, Seen
from scripts import fit_wire_model as fwm

BLUE, GREEN = "blue wire", "green wire"


def look(part, x):
    o = Observation({"T1": Seen(part, 0.0)}, set(), {"T1": 1.0})
    return o, o, [{"terminal": "T1", "score": 1.0, "x": {"edge": x, "across": x}}], {t: 0.9 for t in hardware.TERMINALS} | {"T1": 0.1}


class HeldOutTests(unittest.TestCase):
    def setUp(self):
        self.looks = {f"a/{i:02d}_{k}.png": look(BLUE, [i % 2 + k / 100, 0.1 * (i % 3), 0.5 + 0.01 * (i % 4), 0.1 + 0.01 * i])
                      for i in range(1, 11) for k in range(2)}
        self.truth = {n: {"T1": GREEN if fwm.layout_of(n)[1] % 2 else BLUE} for n in self.looks}

    def test_no_layout_is_in_its_own_fit(self):
        fitted, real = [], bayes.fit_looks

        def spy(examples):
            fitted.append({layout for scenes in examples.values() for layout, _ in scenes})
            return real(examples)
        with mock.patch.object(bayes, "fit_looks", spy):
            fwm.held_out(self.looks, self.truth)
        self.assertEqual(fitted, [{("a", i) for i in range(6, 11)}, {("a", i) for i in range(1, 6)}])

    def test_the_same_layout_number_in_two_sets_is_two_scenes(self):
        looks = {**self.looks, **{n.replace("a/", "b/"): v for n, v in self.looks.items()}}
        truth = {**self.truth, **{n.replace("a/", "b/"): v for n, v in self.truth.items()}}
        self.assertEqual({c: len(s) for c, s in fwm.examples(looks, truth).items()}, {GREEN: 10, BLUE: 10})

    def test_a_given_model_is_scored_without_any_fitting(self):
        model = bayes.fit_looks(fwm.examples(self.looks, self.truth))
        with mock.patch.object(bayes, "fit", side_effect=AssertionError("no training")):
            score, _ = fwm.held_out(self.looks, self.truth, model=model)
        self.assertEqual(sum(score["bayes"].values()), len(self.looks) * len(hardware.TERMINALS))

    def test_the_paper_level_comes_from_the_training_photos_only(self):
        dark = {n: (*v[:3], {**v[3], "T1": 0.4}) if fwm.layout_of(n)[1] == 1 else v for n, v in self.looks.items()}
        rest = {n: v for n, v in dark.items() if fwm.layout_of(n)[1] != 1}
        self.assertAlmostEqual(fwm.fitted(rest, self.truth)["paper"], 0.1)
        self.assertGreater(fwm.fitted(dark, self.truth)["paper"], 0.1)

    def test_photos_of_a_layout_are_one_scene(self):
        got = fwm.examples(self.looks, self.truth)
        self.assertEqual({c: len(s) for c, s in got.items()}, {GREEN: 5, BLUE: 5})

    def test_every_terminal_of_every_photo_is_counted(self):
        score, _ = fwm.held_out(self.looks, self.truth)
        for c in score.values():
            self.assertEqual(sum(c.values()), len(self.looks) * len(hardware.TERMINALS))


if __name__ == "__main__":
    unittest.main()
