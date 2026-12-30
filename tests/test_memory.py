"""What counts as "changed" at a hole, on real photos, and what is remembered about each wire."""
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from assemvio import memory
from assemvio.block import Block
from assemvio.board import Board
from assemvio.memory import LEAD, RECHECK, REMEMBERED, SEEN, UNREAD, WRONG, Scene, WireMemory
from assemvio.vision.photo import SEG_PX_PER_MM, perceive

ROOT = Path(__file__).resolve().parent.parent
PHOTOS, HOLES = ROOT / "test_photos", [f"T{i}" for i in range(1, 9)]
INK = {"red": (60, 40, 200), "blue": (190, 90, 30), "green": (110, 150, 40)}


def scene_of(frame):
    block = Block.load()
    _, _, norm, pose = perceive(frame, Board.load(ROOT / "config" / "board_paper.json"), block=block)
    return memory.take(norm, pose, block, SEG_PX_PER_MM)


def photo(name):
    return cv2.imread(str(PHOTOS / name))


def drawn(shift=0, p0=(60, 90), angle=0.0, **wires):
    """A Scene of drawn wires, drawn(T2="red"): black plug, then the colour. shift: mm along the block."""
    front = np.full((210, 590, 3), 200, np.uint8)
    for slot, colour in wires.items():
        x = round((memory.MARGIN_MM + 2.8 + 5.3 * (int(slot[1:]) - 1) + shift) * 10)
        front[:90, x - 11:x + 12] = 30
        front[90:, x - 7:x + 8] = INK[colour]
    return Scene.of(front, {h: 2.8 + 5.3 * i for i, h in enumerate(HOLES)}, 5.3, p0, angle)


def changed(a, b):
    return [h for h in HOLES if memory.changed(a, b, h)]


class RealPhotoTests(unittest.TestCase):
    """The repo's October photos: one wire, looked at again, taken out, put back, and two others."""
    @classmethod
    def setUpClass(cls):
        cls.first = scene_of(photo("oct29_140515.png"))

    def test_the_same_wire_seconds_later_is_unchanged(self):
        for name in ("oct29_140517.png", "oct29_140527.png"):
            self.assertEqual(changed(self.first, scene_of(photo(name))), [], name)

    def test_a_wire_taken_out_changes_its_hole_only(self):
        self.assertEqual(changed(self.first, scene_of(photo("oct29_140556.png"))), ["T2"])

    def test_a_wire_put_in_changes_its_hole(self):
        empty = scene_of(photo("oct29_140558.png"))
        self.assertIn("T2", changed(empty, scene_of(photo("oct29_140624.png"))))

    def test_a_bumped_camera_changes_nothing(self):   # simulated: the photo shifted, turned and tilted
        frame = photo("oct29_140515.png")
        h, w = frame.shape[:2]
        a = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        b = a + np.float32([[25, 10], [5, 22], [-12, -8], [14, -20]])
        bumped = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(a, b), (w, h), borderMode=cv2.BORDER_REPLICATE)
        self.assertEqual(changed(self.first, scene_of(bumped)), [])

    def test_a_dimmer_lamp_changes_nothing(self):   # simulated: 15% less light
        self.assertEqual(changed(self.first, scene_of((photo("oct29_140515.png") * 0.85).astype(np.uint8))), [])


class DrawnTests(unittest.TestCase):
    def test_a_swapped_colour_in_the_same_place_is_a_change(self):
        for a, b in (("red", "blue"), ("blue", "green"), ("green", "blue")):
            self.assertEqual(changed(drawn(T2=a, T5="red"), drawn(T2=b, T5="red")), ["T2"], (a, b))

    def test_a_wire_nudged_a_millimetre_is_not(self):
        self.assertEqual(changed(drawn(T2="red"), drawn(1.0, T2="red")), [])

    def test_a_soft_shadow_is_not(self):
        a, b = drawn(T2="red"), np.full((210, 590, 3), 200, np.uint8)
        x = round((memory.MARGIN_MM + 2.8 + 5.3) * 10)
        b[:90, x - 11:x + 12], b[90:, x - 7:x + 8] = 30, INK["red"]
        b = (b * (1 - 0.15 * np.linspace(0, 1, 590))[None, :, None]).astype(np.uint8)
        self.assertEqual(changed(a, Scene.of(b, a.holes, 5.3, a.p0, 0.0)), [])

    def test_a_connector_picked_up_and_put_elsewhere_changes_everything(self):
        self.assertEqual(changed(drawn(T2="red"), drawn(T2="red", p0=(90, 90))), HOLES)
        self.assertEqual(changed(drawn(T2="red"), drawn(T2="red", angle=30.0)), HOLES)
        self.assertEqual(changed(drawn(T2="red"), drawn(T2="red", p0=(64, 92), angle=4.0)), [])

    def test_without_a_picture_it_can_t_say_unchanged(self):
        for a, b in ((None, drawn()), (drawn(), None), (None, None)):
            self.assertTrue(memory.changed(a, b, "T2"))


class WireMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = WireMemory(now=lambda: datetime(2026, 12, 30, 9, 0, 0))

    def look(self, scene, step=1, leads=(), **states):
        self.memory.update({"T2": "red wire", "T3": "blue wire"}, states, scene, step, leads)
        return self.memory.wires["T2"].now

    def test_what_was_seen_is_kept_apart_from_what_is_known_now(self):
        red, blue = drawn(T2="red"), drawn(T2="blue")
        self.assertEqual(self.look(red, T2="UNSURE"), UNREAD)
        self.assertEqual(self.look(red, T2="PASS"), SEEN)
        self.assertEqual(self.look(red, 2, T2="UNSURE"), REMEMBERED)
        self.assertEqual(self.look(blue, 3, T2="UNSURE"), RECHECK)
        wire = self.memory.wires["T2"]
        self.assertEqual((wire.first["step"], wire.last["step"]), (1, 1))
        self.assertEqual([h["what"] for h in wire.history], ["seen", "changed"])

    def test_a_change_stays_until_the_camera_reads_the_hole_again(self):
        red, blue = drawn(T2="red"), drawn(T2="blue")
        self.look(red, T2="PASS")
        self.look(blue, T2="UNSURE")
        self.assertEqual(self.look(red, T2="UNSURE"), RECHECK)   # looking the same again proves nothing
        self.assertEqual(self.look(red, 4, T2="PASS"), SEEN)
        self.assertEqual(self.memory.wires["T2"].first["step"], 1)
        self.assertEqual(self.memory.wires["T2"].last["step"], 4)

    def test_wrong_or_gone_is_not_remembered_as_right(self):
        red = drawn(T2="red")
        self.look(red, T2="PASS")
        self.assertEqual(self.look(red, T2="FAIL"), WRONG)
        self.assertEqual(self.look(red, T2="UNSURE"), RECHECK)

    def test_a_lead_s_word_is_never_a_sighting(self):
        self.assertEqual(self.look(drawn(T2="red"), leads=("T2",), T2="UNSURE"), LEAD)
        self.assertIsNone(self.memory.wires["T2"].first)

    def test_a_camera_gap_puts_every_wire_up_for_rechecking(self):
        red = drawn(T2="red")
        self.look(red, T2="PASS")
        self.memory.disturbed("the camera was gone")
        self.assertEqual(self.memory.wires["T2"].now, RECHECK)
        self.assertEqual(self.look(red, T2="UNSURE"), RECHECK)

    def test_no_picture_means_recheck_not_remembered(self):
        self.look(None, T2="PASS")
        self.assertEqual(self.look(None, T2="UNSURE"), RECHECK)


if __name__ == "__main__":
    unittest.main()
