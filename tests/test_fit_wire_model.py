"""scripts/fit_wire_model.py: a layout is never scored by a model that was fitted on it."""
import unittest
from unittest import mock

import numpy as np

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


class StandInTests(HeldOutTests):
    """Recoloured photos stand in for colours nobody taught."""

    def setUp(self):
        super().setUp()
        self.extra = {n: {"orange": v[2][0]["x"]} for n, v in self.looks.items()}

    def classes(self, looks, truth):
        return set(fwm.fitted(looks, truth, self.extra)["looks"]["edge"]["classes"])

    def test_they_are_their_own_class_until_the_colour_is_taught(self):
        self.assertIn("? orange", self.classes(self.looks, self.truth))
        self.assertNotIn("? orange", self.classes(self.looks, {**self.truth, "a/01_0.png": {"T1": "orange wire"}}))

    def test_a_held_out_layout_lends_no_stand_ins(self):
        some = {n: v for n, v in self.looks.items() if fwm.layout_of(n)[1] <= 4}
        m = fwm.fitted(some, self.truth, self.extra)
        self.assertEqual(m["looks"]["edge"]["classes"]["? orange"]["n"], 4)

    def test_recolouring_changes_yellow_and_nothing_else(self):
        img = np.full((2, 4, 3), 190, np.uint8)
        img[:, 1], img[:, 2], img[:, 3] = (40, 180, 185), (40, 40, 180), (150, 70, 30)   # yellow, red, blue
        out = fwm.recolour(img, fwm.STAND_INS["orange"]).astype(int)
        self.assertLess(out[0, 1, 1], 130)            # green light now taken too
        self.assertGreater(out[0, 1, 2], 160)
        np.testing.assert_allclose(out[:, [0, 2, 3]], img[:, [0, 2, 3]], atol=1)


class NewColourTests(unittest.TestCase):
    """Teaching a colour must not add wrong answers on the ones already known."""
    looks = {f"a/{i:02d}_0.png": look(p, [0.0, 0.0, 0.5, 0.1]) for i, p in enumerate((BLUE, BLUE, GREEN), 1)}
    truth = {"a/01_0.png": {"T1": BLUE}, "a/02_0.png": {"T1": BLUE}, "a/03_0.png": {"T1": GREEN}}

    def broke(self, misses, before=()):
        with mock.patch.object(fwm, "held_out", return_value=({}, dict(before))):
            return fwm.newly_wrong(self.looks, self.truth, {BLUE, bayes.NOT_A_WIRE}, misses)

    def test_a_new_wrong_answer_on_a_known_colour_is_reported(self):
        miss = {f"a layout 1 T1: {BLUE} read as {GREEN}": 1}
        self.assertEqual(self.broke(miss), {BLUE: 1})
        self.assertEqual(self.broke(miss, before=miss), {})

    def test_not_sure_and_misses_on_the_new_colour_itself_are_not(self):
        self.assertEqual(self.broke({f"a layout 1 T1: {BLUE} read as ?": 1, f"a layout 3 T1: {GREEN} read as {BLUE}": 1}), {})

    def test_every_hole_is_counted_under_what_was_in_it(self):
        parts = fwm.by_part(self.looks, self.truth, {f"a layout 1 T1: {BLUE} read as ?": 1})
        self.assertEqual(dict(parts[BLUE]), {"right": 1, "not sure": 1})
        self.assertEqual(sum(sum(c.values()) for c in parts.values()), 3 * len(hardware.TERMINALS))


if __name__ == "__main__":
    unittest.main()
