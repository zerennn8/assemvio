"""scripts/capture_set.py: the wiring layouts it asks for. No camera."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.capture_set import COLOURS, layouts, main, marker_note, record


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.sets = layouts(30, 6)

    def test_same_list_every_time_and_no_repeats(self):
        self.assertEqual(self.sets, layouts(30, 6))
        self.assertEqual(len({tuple(sorted(s.items())) for s in self.sets}), 30)

    def test_each_wire_is_in_one_real_hole_and_no_hole_has_two(self):
        for s in self.sets:
            self.assertTrue(1 <= len(s) <= len(COLOURS))
            self.assertEqual(len(set(s.values())), len(s))
            self.assertTrue(set(s) <= {f"T{i}" for i in range(1, 7)})

    def test_one_wire_changes_at_a_time(self):
        where = lambda s: {c: t for t, c in s.items()}
        for a, b in zip(self.sets, self.sets[1:]):
            self.assertEqual(sum(where(a).get(c) != where(b).get(c) for c in COLOURS), 1, (a, b))

    def test_every_colour_is_seen_in_every_hole(self):
        seen = {(t, c) for s in self.sets for t, c in s.items()}
        self.assertEqual(len(seen), 6 * len(COLOURS))


class FocusTests(LayoutTests):
    """--focus green,blue: both in every layout, and each in every hole within 15."""

    def setUp(self):
        self.sets = layouts(15, 6, focus=("green", "blue"))

    def test_same_list_every_time_and_no_repeats(self):
        self.assertEqual(self.sets, layouts(15, 6, focus=("green", "blue")))
        self.assertEqual(len({tuple(sorted(s.items())) for s in self.sets}), 15)

    def test_every_colour_is_seen_in_every_hole(self):
        for c in ("green", "blue"):
            self.assertEqual({t for s in self.sets for t, k in s.items() if k == c}, {f"T{i}" for i in range(1, 7)})
        self.assertTrue(all({"green", "blue"} <= set(s.values()) for s in self.sets))
        self.assertEqual({c for s in self.sets for c in s.values()}, set(COLOURS))   # the others still turn up


class NewColourTests(unittest.TestCase):
    """--colours: teaching orange and black, in as few layouts as cover every hole."""
    SIX = (*COLOURS, "orange", "black")

    def test_new_colours_visit_every_hole(self):
        new = layouts(15, 6, focus=("orange", "black"), colours=self.SIX)
        self.assertEqual(len({tuple(sorted(s.items())) for s in new}), 15)
        for c in ("orange", "black"):
            self.assertEqual({t for s in new for t, k in s.items() if k == c}, {f"T{i}" for i in range(1, 7)})

    def test_a_hole_is_always_left_free(self):
        for s in layouts(40, 6, colours=self.SIX):
            self.assertLess(len(s), 6)

    def test_a_colour_it_has_no_name_for_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--colours", "red,mauve"])


class NewLayoutTests(unittest.TestCase):
    """--avoid: a test set must not repeat layouts the checker was fitted on."""

    def test_nothing_already_photographed_comes_back(self):
        old = layouts(30, 6) + layouts(15, 6, focus=("green", "blue"))
        new = layouts(15, 6, avoid=old)
        self.assertEqual(len(new), 15)
        self.assertFalse([s for s in new if s in old])
        self.assertEqual(new, layouts(15, 6, avoid=old))
        for c in COLOURS:   # still a fair test of every colour
            self.assertGreaterEqual(len({t for s in new for t, k in s.items() if k == c}), 3, c)   # 15 placements at most


class MarkerTests(unittest.TestCase):
    def test_the_first_layout_needs_all_four_and_later_ones_three(self):
        at = {0: (1400, 80), 1: (1380, 760), 2: (700, 730), 3: (710, 50)}
        some = lambda *ids: {m: at[m] for m in ids}
        self.assertIsNone(marker_note(at, first=True))
        self.assertIn("top left", marker_note(some(0, 1, 2), first=True))       # placed from the other three
        self.assertIn("bottom right", marker_note(some(0, 2, 3), first=True))
        self.assertIsNone(marker_note(some(0, 1, 2), first=False))     # a wire may cover one
        self.assertIsNotNone(marker_note(some(0, 1), first=False))
        self.assertIsNotNone(marker_note({}, first=True))


class RecordTests(unittest.TestCase):
    def test_truth_is_the_layout_asked_for_in_the_same_format_as_test_photos(self):
        with tempfile.TemporaryDirectory() as d:
            record(Path(d), 3, {"T2": "red"}, ["03_0.png", "03_1.png"])
            record(Path(d), 4, {"T1": "blue"}, ["04_0.png"])
            self.assertEqual(json.loads((Path(d) / "truth.json").read_text()),
                             {"03_0.png": {"T2": "red wire"}, "03_1.png": {"T2": "red wire"},
                              "04_0.png": {"T1": "blue wire"}})


if __name__ == "__main__":
    unittest.main()
