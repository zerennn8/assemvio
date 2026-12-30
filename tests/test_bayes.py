"""assemvio/bayes.py: what each traced strip is (a wire colour, or not a wire), with how sure, learned from photos."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from assemvio import bayes, hardware
from assemvio.crosscheck import CrossCheckVerifier, Look
from assemvio.observe import Observation, Seen
from assemvio.shape import find_wires
from tests import test_shape as drawn

CENTRES = {"-": (0.0, 0.0, 0.1, 0.5), "red wire": (-0.1, 1.5, 0.6, 0.1), "blue wire": (-1.0, -0.6, 0.6, 0.1),
           "yellow wire": (1.0, 0.2, 0.6, 0.1), "green wire": (-0.2, -0.6, 0.4, 0.15)}


def scenes(n=12, spread=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return {c: {i: [list(rng.normal(m, spread)) for _ in range(5)] for i in range(n)} for c, m in CENTRES.items()}


MODEL = bayes.fit(scenes())


def obs(parts, scores=None):
    return Observation({s: Seen(p, 30.0) for s, p in parts.items()}, set(), scores or {s: 1.0 for s in parts})


PAIR = {"sure": 0.95, "looks": {"edge": MODEL, "across": MODEL}}


def strip(slot, x, score=1.0, across=None):
    return {"terminal": slot, "score": score, "x": {"edge": x, "across": x if across is None else across}}


class PosteriorTests(unittest.TestCase):
    def test_each_class_is_recognised_at_its_centre(self):
        for name, x in CENTRES.items():
            p = bayes.posterior(x, MODEL)
            self.assertAlmostEqual(sum(p.values()), 1.0)
            self.assertEqual(max(p, key=p.get), name)
            self.assertGreater(p[name], 0.95)

    def test_halfway_between_two_colours_is_not_sure(self):
        x = np.mean([CENTRES["blue wire"], CENTRES["green wire"]], axis=0)
        self.assertLess(max(bayes.posterior(x, MODEL).values()), 0.95)

    def test_few_scenes_make_it_less_sure_than_many(self):
        x = np.array(CENTRES["blue wire"]) + [0.15, 0, 0, 0]
        few, many = (bayes.posterior(x, bayes.fit(scenes(n)))["blue wire"] for n in (2, 40))
        self.assertLess(few, many)

    def test_repeating_photos_of_the_same_scenes_adds_no_certainty(self):
        once = scenes()
        again = {c: {k: v * 4 for k, v in g.items()} for c, g in once.items()}
        a, b = bayes.fit(once), bayes.fit(again)
        for c in CENTRES:
            self.assertEqual(a["classes"][c]["df"], b["classes"][c]["df"])
            np.testing.assert_allclose(a["classes"][c]["scale"], b["classes"][c]["scale"])

    def test_a_model_survives_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.json"
            path.write_text(json.dumps(MODEL))
            back = bayes.load(path)
        x = CENTRES["green wire"]
        self.assertEqual(bayes.posterior(x, back), bayes.posterior(x, MODEL))


class FuseTests(unittest.TestCase):
    """The strip's class replaces both witnesses' reading at its hole; everything else stays as it was."""

    def test_green_that_both_called_blue_comes_out_green(self):
        s, c = bayes.fuse(obs({"T1": "blue wire"}), obs({"T1": "blue wire"}),
                          [strip("T1", CENTRES["green wire"])], PAIR)
        self.assertEqual((s.occupied["T1"].part, c.occupied["T1"].part), ("green wire", "green wire"))
        self.assertEqual(s.occupied["T1"].theta_deg, 30.0)

    def test_a_shadow_is_dropped_from_both(self):
        s, c = bayes.fuse(obs({"T2": "wire"}), obs({"T2": "blue wire"}), [strip("T2", CENTRES["-"])], PAIR)
        self.assertEqual((dict(s.occupied), dict(c.occupied)), ({}, {}))

    def test_not_sure_makes_the_terminal_unsure_not_pass(self):
        x = np.mean([CENTRES["blue wire"], CENTRES["green wire"]], axis=0)
        s, c = bayes.fuse(obs({"T3": "blue wire"}), obs({"T3": "blue wire"}), [strip("T3", x)], PAIR)
        self.assertLess(s.scores["T3"], hardware.SHAPE_MIN_SCORE)
        from assemvio.board import Board
        from assemvio.plan import Plan
        plan = Plan.from_dict({"steps": [{"id": 1, "instruction": "", "verification": "visual",
                                          "place": [{"slot": "T3", "part": "blue wire"}]}]},
                              Board.load(hardware.CONFIG / "board_paper.json"))
        self.assertEqual(CrossCheckVerifier(plan, 0).update(Look(s, c)).state, "UNSURE")

    def test_a_strip_the_shape_check_doubts_stays_doubted(self):
        s, _ = bayes.fuse(obs({"T4": "red wire"}, {"T4": 0.3}), obs({"T4": "red wire"}),
                          [strip("T4", CENTRES["red wire"], 0.3)], PAIR)
        self.assertLess(s.scores["T4"], hardware.SHAPE_MIN_SCORE)

    def test_a_wire_only_colour_sees_is_still_a_disagreement(self):
        s, c = bayes.fuse(obs({}), obs({"T5": "red wire"}), [], PAIR)
        self.assertEqual((dict(s.occupied), c.occupied["T5"].part), ({}, "red wire"))

    def test_two_sure_measurements_that_differ_are_not_sure(self):
        for one, other in (("green wire", "blue wire"), ("blue wire", "green wire"), ("-", "green wire"), ("red wire", "-")):
            with self.subTest(edge=one, across=other):
                s, c = bayes.fuse(obs({"T3": "blue wire"}), obs({"T3": "blue wire"}),
                                  [strip("T3", CENTRES[one], across=CENTRES[other])], PAIR)
                self.assertLess(s.scores["T3"], hardware.SHAPE_MIN_SCORE)
                self.assertNotEqual(s.occupied["T3"].part, "-")

    def test_inputs_are_not_changed(self):
        a, b = obs({"T2": "wire"}), obs({"T2": "blue wire"})
        bayes.fuse(a, b, [strip("T2", CENTRES["-"])], PAIR)
        self.assertEqual((a.occupied["T2"].part, b.occupied["T2"].part), ("wire", "blue wire"))


class FeatureTests(unittest.TestCase):
    def test_features_of_a_drawn_red_and_blue_lead(self):
        img = drawn.paper()
        drawn.lead(img, 2, drawn.RED)
        drawn.lead(img, 5, drawn.BLUE)
        rows = find_wires(img, drawn.POSE, drawn.BLOCK, drawn.PX)
        x = {r["terminal"]: f for r, f in zip(rows, bayes.features(img, drawn.POSE, rows, drawn.PX))}
        x = {t: f["edge"] for t, f in x.items()}
        self.assertGreater(x["T2"][1], 0.5)      # red: R well over G
        self.assertLess(x["T5"][0], -0.4)        # blue: B well over G
        self.assertLess(max(x["T2"][3], x["T5"][3]), 0.3)   # both have a black plug

    def test_a_nearly_black_channel_hardly_moves_it(self):
        """Red is almost 0 on a green wire: as a ratio, a few grey levels there moved green onto blue (Dec 30)."""
        x = []
        for red in (4, 16):
            img = drawn.paper()
            drawn.lead(img, 3, (90, 110, red))
            rows = find_wires(img, drawn.POSE, drawn.BLOCK, drawn.PX)
            x += [f["edge"] for r, f in zip(rows, bayes.features(img, drawn.POSE, rows, drawn.PX)) if r["terminal"] == "T3"]
        self.assertEqual(len(x), 2)
        np.testing.assert_allclose(x[0], x[1], atol=0.1)


class AcrossTests(unittest.TestCase):
    """The second measurement: the light a wire takes away across its width, against the paper either side of it."""

    def across(self, img):
        rows = find_wires(img, drawn.POSE, drawn.BLOCK, drawn.PX)
        return {r["terminal"]: f["across"] for r, f in zip(rows, bayes.features(img, drawn.POSE, rows, drawn.PX))}

    def test_warm_light_cancels(self):
        img = drawn.paper()
        drawn.lead(img, 2, drawn.RED)
        drawn.lead(img, 5, drawn.BLUE)
        cool = self.across(img)
        warm = self.across((img * np.array([0.75, 0.9, 1.0])).astype(np.uint8))
        for t in ("T2", "T5"):
            np.testing.assert_allclose(warm[t][:2], cool[t][:2], atol=0.12)

    def test_it_reads_the_wire_and_not_the_shadow_beside_it(self):
        img = drawn.paper()
        drawn.lead(img, 4, drawn.BLUE)
        alone = self.across(img)["T4"]
        shaded = drawn.paper()
        x, y = drawn.POSE.hole_center(4, drawn.BLOCK)
        drawn.line(shaded, [(x + 2.6, y + 9), (x + 2.6, y + 30)], (120, 125, 140), 2.2)   # soft-ish brown band
        drawn.lead(shaded, 4, drawn.BLUE)
        x = self.across(shaded)["T4"]
        self.assertAlmostEqual(x[1], alone[1], delta=0.35)
        self.assertGreater(x[0], alone[0] - 0.35)   # blue light is hardly taken: the shadow may only make it bluer


class EmptyTests(unittest.TestCase):
    """A hole is empty only where bare paper shows in front of it: beside a dark shadow a real plug was not traced."""
    MODEL = {**PAIR, "paper": 0.3}

    def low(self, shape, t):
        return t in shape.occupied and shape.scores[t] < hardware.SHAPE_MIN_SCORE

    def test_nothing_traced_but_dark_is_not_sure_and_paper_is_empty(self):
        s, _ = bayes.fuse(obs({}), obs({}), [], self.MODEL, {"T5": 0.9, "T6": 0.1})
        self.assertTrue(self.low(s, "T6"))
        self.assertNotIn("T5", s.occupied)

    def test_a_strip_read_as_shadow_on_a_dark_hole_is_not_sure(self):
        s, _ = bayes.fuse(obs({"T3": "wire"}), obs({}), [strip("T3", CENTRES["-"])], self.MODEL, {"T3": 0.2})
        self.assertTrue(self.low(s, "T3"))

    def test_a_traced_wire_keeps_its_reading(self):
        s, _ = bayes.fuse(obs({"T3": "blue wire"}), obs({}), [strip("T3", CENTRES["green wire"])], self.MODEL, {"T3": 0.1})
        self.assertEqual((s.occupied["T3"].part, s.scores["T3"]), ("green wire", 1.0))

    def test_the_step_check_says_not_sure_about_it(self):
        from assemvio.plan import Plan
        plan = Plan.from_dict({"steps": [{"id": 1, "instruction": "", "verification": "visual",
                                          "place": [{"slot": "T6", "part": "red wire"}]}]}, None)
        s, c = bayes.fuse(obs({}), obs({}), [], self.MODEL, {"T6": 0.1})
        self.assertEqual(CrossCheckVerifier(plan, 0).update(Look(s, c)).state, "UNSURE")

    def test_a_model_without_the_level_works_as_before(self):
        s, _ = bayes.fuse(obs({}), obs({}), [], PAIR, {"T6": 0.1})
        self.assertFalse(s.occupied)

    def test_a_plug_is_dark_and_paper_is_not(self):
        img = drawn.paper()
        drawn.lead(img, 2, drawn.RED)
        d = bayes.plug_area(img, drawn.POSE, drawn.BLOCK, drawn.PX)
        self.assertLess(d["T2"], 0.3)
        self.assertGreater(d["T6"], 0.8)

    def test_an_empty_row_in_the_dark_is_not_sure_even_with_no_strips_at_all(self):
        dark = (drawn.paper() * 0.1).astype(np.uint8)
        s, _ = bayes.apply(obs({}), obs({}), [], dark, drawn.POSE, drawn.PX, self.MODEL, drawn.BLOCK)
        self.assertTrue(self.low(s, "T1"))

    def test_the_level_is_what_nearly_all_plugs_are_darker_than(self):
        level = bayes.paper_level({i: [0.1 + i / 1000] * 5 for i in range(100)})
        self.assertAlmostEqual(level, 0.198, places=3)


class ApplyTests(unittest.TestCase):
    def look(self, model):
        img = drawn.paper()
        drawn.lead(img, 2, drawn.RED)
        rows = find_wires(img, drawn.POSE, drawn.BLOCK, drawn.PX)
        shape, colour = obs({"T2": "wire"}), obs({})
        return (shape, colour), bayes.apply(shape, colour, rows, img, drawn.POSE, drawn.PX, model, drawn.BLOCK)

    def test_without_a_model_both_checks_are_untouched(self):
        before, after = self.look(None)
        self.assertIs(after[0], before[0])
        self.assertIs(after[1], before[1])

    def test_with_a_model_the_strip_is_read_by_it(self):
        _, (shape, _) = self.look(PAIR)
        self.assertEqual(shape.occupied["T2"].part, "red wire")


class ConfigTests(unittest.TestCase):
    def test_the_old_block_has_no_model_so_nothing_changes_there(self):
        self.assertIsNone(hardware.wire_model_json(hardware.CONFIG / "terminal_block.json"))

    def test_the_taped_row_names_a_model_that_loads(self):
        model = bayes.load(hardware.wire_model_json(hardware.CONFIG / "terminal_block_6.json"))
        for look in ("edge", "across"):
            self.assertEqual(set(model["looks"][look]["classes"]), set(CENTRES))
        self.assertEqual(model["sure"], 0.95)
        self.assertTrue(0.05 < model["paper"] < 0.5)

    def test_the_saved_model_is_sure_of_its_own_average_wire(self):
        model = bayes.load(hardware.wire_model_json(hardware.CONFIG / "terminal_block_6.json"))
        for look, fitted in model["looks"].items():
            for name, c in fitted["classes"].items():
                with self.subTest(look=look, wire=name):
                    self.assertGreaterEqual(bayes.posterior(c["mean"], fitted)[name], model["sure"])


if __name__ == "__main__":
    unittest.main()
