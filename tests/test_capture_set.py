"""scripts/capture_set.py: the wiring layouts it asks for. No camera."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.capture_set import COLOURS, layouts, record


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
