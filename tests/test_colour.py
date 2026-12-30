"""assemvio/colour.py: wires found by HSV alone (no shape check), assigned to block holes, as the shape check's second witness."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from assemvio.block import Block, find_block
from assemvio.board import Board
from assemvio.colour import WIRE_COLOURS, colour_mask, colour_observation
from assemvio.normalize import MAX_GAIN, too_dim
from assemvio.observe import classify_color

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
BLOCK = Block.load(ROOT / "config" / "terminal_block.json")
PX = 6
GREEN, RED, BLUE, YELLOW, BLACK = (40, 170, 40), (40, 40, 200), (200, 80, 30), (30, 200, 220), (25, 25, 25)


def scene(wires=(), block=True):
    """Normalized board (paper 190) at PX px/mm: the block square to the paper with its hole-1 front corner at
    (59, 92), and wires [(hole, color)] each with a black shroud from the block to 7 mm out, then the colored
    insulation running away from the block."""
    img = np.full((170 * PX, 170 * PX, 3), 190, np.uint8)
    if block:
        cv2.rectangle(img, (59 * PX, 74 * PX), (112 * PX, 92 * PX), GREEN, -1)
    for hole, color in wires:
        x = 59 + BLOCK.hole1_mm + (hole - 1) * BLOCK.pitch_mm
        cv2.line(img, (round(x * PX), 92 * PX), (round(x * PX), 99 * PX), BLACK, round(2.5 * PX))
        cv2.line(img, (round(x * PX), 99 * PX), (round((x - 20) * PX), 165 * PX), color, round(1.5 * PX))
    return img


def observe(img):
    pose = find_block(img, PX, BOARD, BLOCK)
    return colour_observation(img, pose, BLOCK, PX)


class ColourMaskTests(unittest.TestCase):
    def test_mask_is_a_stricter_classify_color(self):
        # Everything the witness calls a colour, classify_color calls the same colour; not the other way round.
        hsv = np.array([[[0, 200, 200], [175, 200, 200], [110, 200, 200], [28, 200, 200], [60, 200, 200],
                         [0, 30, 200], [0, 200, 40], [110, 200, 40], [5, 80, 78], [110, 73, 92]]], np.uint8)
        for colour in WIRE_COLOURS:
            for pixel, hit in zip(hsv[0], colour_mask(hsv, colour)[0]):
                if hit:
                    self.assertEqual(classify_color(pixel), colour, (colour, pixel))

    def test_witness_red_starts_at_hue_165_too(self):
        hsv = np.array([[[168, 140, 156], [160, 140, 156]]], np.uint8)
        self.assertEqual(list(colour_mask(hsv, "red")[0]), [True, False])

    def test_shroud_pixels_are_not_wire(self):
        # Medians of black-shroud pixels that read red / blue after the paper gains (10 Oct 28 frames):
        # red-hued S 82 V 78, blue-hued S 73 V 92. Real insulation medians: red S 140 V 156, blue S 137 V 96.
        hsv = np.array([[[5, 82, 78], [110, 73, 92], [175, 140, 156], [105, 137, 96]]], np.uint8)
        self.assertEqual(list(colour_mask(hsv, "red")[0]), [False, False, True, False])
        self.assertEqual(list(colour_mask(hsv, "blue")[0]), [False, False, False, True])

    def test_black_and_green_are_not_wire_colours(self):
        # Shrouds are black and the block is green: colour alone can't tell those from wires.
        self.assertEqual(set(WIRE_COLOURS), {"red", "blue", "yellow"})


class ColourObservationTests(unittest.TestCase):
    def test_red_t2_blue_t3(self):
        obs, rows = observe(scene([(2, RED), (3, BLUE)]))
        self.assertEqual({s: o.part for s, o in obs.occupied.items()}, {"T2": "red wire", "T3": "blue wire"})
        self.assertEqual(obs.occluded, set())
        self.assertTrue(all(r["dist_mm"] < 9 for r in rows), rows)    # the colour starts 7 mm out

    def test_yellow_and_a_far_hole(self):
        obs, _ = observe(scene([(6, YELLOW)]))
        self.assertEqual({s: o.part for s, o in obs.occupied.items()}, {"T6": "yellow wire"})

    def test_a_thin_broken_up_wire_is_still_one_wire(self):
        # Overnight frames: the red insulation shows ~0.6 mm wide in short pieces (~3 mm2 in all after the
        # thresholds). A 1 mm close joins pieces 0.5 mm apart; the 2 mm2 floor keeps the joined wire.
        img = scene()
        x = round((59 + BLOCK.hole1_mm + BLOCK.pitch_mm) * PX)   # hole 2
        for y0 in range(99, 107, 2):                              # 1.5 mm pieces, 0.5 mm gaps, 0.7 mm wide
            cv2.rectangle(img, (x - 2, y0 * PX), (x + 2, round((y0 + 1.5) * PX)), RED, -1)
        self.assertEqual({s: o.part for s, o in observe(img)[0].occupied.items()}, {"T2": "red wire"})

    def test_printed_ink_in_front_of_the_block_is_not_a_wire(self):
        # Oct 29 live run: the label "T2 - (black lead)" read blue in front of T4: a 0.5-0.7 mm tall stroke,
        # 7 mm out, with nothing running away from the block. Real insulation runs away >= 4 mm (builder).
        img = scene()
        x = 59 + BLOCK.hole1_mm + 3 * BLOCK.pitch_mm                       # hole 4
        cv2.rectangle(img, (round((x - 2.5) * PX), round(99 * PX)), (round((x + 2.5) * PX), round(99.7 * PX)), BLUE, -1)
        self.assertEqual(observe(img)[0].occupied, {})

    def test_a_shroud_at_the_block_face_is_not_a_wire(self):
        # Oct 29: the red wire's black shroud read blue from ~1 mm to 6-9 mm out (runs 5-8 mm, so the 4 mm rule
        # keeps it). Builder: insulation must reach >= 10 mm from the block face. Every real wire reached > 12 mm.
        img = scene()
        x = 59 + BLOCK.hole1_mm + BLOCK.pitch_mm                           # hole 2
        cv2.rectangle(img, (round((x - 1) * PX), round(93 * PX)), (round((x + 1) * PX), round(100 * PX)), BLUE, -1)
        self.assertEqual(observe(img)[0].occupied, {})

    def test_a_wire_that_starts_near_the_reach_limit_still_counts(self):
        # Its 4 mm run is measured past the 15 mm reach, so a wire first seen 13 mm out isn't cut short.
        img = scene()
        x = 59 + BLOCK.hole1_mm + BLOCK.pitch_mm                           # hole 2
        cv2.line(img, (round(x * PX), round(105 * PX)), (round(x * PX), round(140 * PX)), RED, round(1.5 * PX))
        self.assertEqual({s: o.part for s, o in observe(img)[0].occupied.items()}, {"T2": "red wire"})

    def test_black_wire_and_empty_board_are_not_seen(self):
        self.assertEqual(observe(scene([(4, BLACK)]))[0].occupied, {})
        self.assertEqual(observe(scene())[0].occupied, {})

    def test_a_wire_lying_beyond_reach_is_not_in_a_hole(self):
        img = scene()
        cv2.line(img, (80 * PX, 110 * PX), (60 * PX, 160 * PX), RED, round(1.5 * PX))   # 18 mm out
        self.assertEqual(observe(img)[0].occupied, {})


class RealPhotoTests(unittest.TestCase):
    def colour_obs(self, name):
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.vision.rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
        _, H_board2img = _fit(_gray(img), BOARD)
        norm, _, _ = normalize_paper(warp_board(img, H_board2img, BOARD, PX), PX)
        obs, _ = colour_observation(norm, find_block(norm, PX, BOARD, BLOCK), BLOCK, PX)
        return {s: o.part for s, o in obs.occupied.items()}

    def test_baseline(self):
        self.assertEqual(self.colour_obs("01_baseline.png"), {"T2": "red wire", "T3": "blue wire"})

    def test_moved_block(self):
        self.assertEqual(self.colour_obs("02_block_moved.png"), {"T2": "red wire", "T3": "blue wire"})

    def test_todays_frame_has_no_phantom_blue_from_printed_ink(self):
        self.assertNotIn("T4", self.colour_obs("04_edge_shadow.png"))

    def test_oct29_live_run_frames_match_truth(self):
        # Regression: the Oct 29 live run (red in T2, lamp falloff, label ink and shroud reading blue, red at
        # hue 168-169). Two looks had the wire out of the board: their truth is empty.
        import json
        truth = json.loads((ROOT / "test_photos" / "truth.json").read_text())
        names = sorted(n for n in truth if n.startswith("oct29_140")) + ["04_edge_shadow.png"]   # the 14:05 run
        self.assertEqual(len(names), 8)
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(self.colour_obs(name), truth[name])

    def test_oct29_after_the_block_moved(self):
        self.assertEqual(self.colour_obs("oct29_144512.png"), {"T2": "red wire"})
        self.assertEqual(self.colour_obs("oct29_145116.png"), {"T3": "red wire", "T4": "blue wire"})

    def test_slanted_wire_reads_its_own_hole(self):
        # Live bug, Oct 29: the single blob pixel nearest the block sat on the slanted wire's lower edge, so red
        # in T3 read T2. The end is now the mean of the blob's pixels within 2 mm of the face, as the shape check's is.
        self.assertEqual(self.colour_obs("oct29_144847.png"), {"T3": "red wire", "T4": "blue wire"})

    def test_slanted_wire_cross_check_agrees_with_shape(self):
        # the shape check's ends for this frame (tests/test_block.py, from the cache) put red in T3 and blue in T4; before the
        # tip-mean fix colour said T2, and the cross-check asked to look again at T2 and T3.
        from assemvio.block import assign
        from assemvio.crosscheck import disagreements
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.observe import Observation, Seen
        from assemvio.vision.rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / "oct29_144847.png"), cv2.IMREAD_COLOR)
        _, H_board2img = _fit(_gray(img), BOARD)
        norm, _, _ = normalize_paper(warp_board(img, H_board2img, BOARD, PX), PX)
        pose = find_block(norm, PX, BOARD, BLOCK)
        shape = Observation({assign(np.array(e), pose, BLOCK, 15)[0]: Seen(p, 0)
                           for e, p in [((75.5, 118.4), "red wire"), ((82.4, 110.5), "blue wire")]}, set())
        colour, _ = colour_observation(norm, pose, BLOCK, PX)
        self.assertEqual(disagreements(shape, colour), [])

    # Oct 29 14:47-14:56, truth by eye (sockets counted from the hole-1 end). Stored as JPEG q90 at full size
    # (123-128 KB; PNG is 620-670 KB): same slots and ends within 0.5 mm as the PNG. Smaller sizes move the pose.
    BLURRED = ("oct29_144845.jpg", "oct29_145611.jpg")   # a red-brown smear (looks like a hand's shadow) sits left of the red wire
    # the shape check's wire ends for these frames, from the cached responses on the original PNGs (observe.wire_ends).
    SAM_ENDS = {"oct29_144845.jpg": [((75.5, 117.9), "red wire"), ((82.3, 110.4), "blue wire")],
                "oct29_145611.jpg": [((77.7, 111.1), "red wire"), ((83.3, 110.7), "blue wire")]}

    def test_oct29_144703_single_red_wire_reads_t2(self):
        self.assertEqual(self.colour_obs("oct29_144703.jpg"), {"T2": "red wire"})

    @unittest.expectedFailure
    def test_colour_alone_reads_truth_on_the_blurred_frames(self):
        """oct29_144845 and oct29_145611. Known open bug: red blob ~4–6 mm left of wire."""
        # KNOWN BUG, not fixed here: colour reads red in T2 on both (blob at x ~71 mm, 4-6 mm from the wire the shape check
        # sees), with a margin of 2 mm to the hole boundary, so the error isn't a near miss. Remove the
        # expectedFailure when colour stops reading the smear.
        import json
        truth = json.loads((ROOT / "test_photos" / "truth.json").read_text())
        for name in self.BLURRED:
            with self.subTest(name=name):
                self.assertEqual(self.colour_obs(name), truth[name])

    def test_cross_check_flags_colour_misreads_instead_of_passing_them(self):
        # Colour is wrong on these (above) and the shape check is right, so the witnesses must disagree on T2 and T3: the
        # cross-check looks again (VERIFYING) and never settles on colour's wrong slot.
        from assemvio.block import assign
        from assemvio.crosscheck import disagreements
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.observe import Observation, Seen
        from assemvio.vision.rig import _fit, _gray
        for name in self.BLURRED:
            with self.subTest(name=name):
                img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
                _, H_board2img = _fit(_gray(img), BOARD)
                norm, _, _ = normalize_paper(warp_board(img, H_board2img, BOARD, PX), PX)
                pose = find_block(norm, PX, BOARD, BLOCK)
                shape = Observation({assign(np.array(e), pose, BLOCK, 15)[0]: Seen(p, 0)
                                   for e, p in self.SAM_ENDS[name]}, set())
                colour, _ = colour_observation(norm, pose, BLOCK, PX)
                self.assertEqual(sorted(shape.occupied), ["T3", "T4"])   # the shape check is right (truth: red T3, blue T4)
                self.assertEqual(disagreements(shape, colour), ["T2", "T3"])

    def test_overnight_static_scene(self):
        self.assertEqual(self.colour_obs("03_overnight_static.png"), {"T2": "red wire", "T3": "blue wire"})


if __name__ == "__main__":
    unittest.main()


class DimLightTests(unittest.TestCase):
    """LX-5: when the paper needs a gain above MAX_GAIN to reach its target, the colour threshold is guessing
    from noise: the witness abstains (sees nothing), so every wire the shape check found becomes UNSURE."""

    def setUp(self):
        self.img = scene([(1, RED)])
        self.pose = find_block(self.img, PX, BOARD, BLOCK)

    def test_normal_light_sees_the_wire(self):
        obs, _ = colour_observation(self.img, self.pose, BLOCK, PX, gains=np.array([1.0, 1.1, 1.0]))
        self.assertEqual({s: o.part for s, o in obs.occupied.items()}, {"T1": "red wire"})

    def test_a_gain_of_exactly_the_limit_still_sees(self):
        obs, _ = colour_observation(self.img, self.pose, BLOCK, PX, gains=np.array([1.0, MAX_GAIN, 1.0]))
        self.assertTrue(obs.occupied)

    def test_any_one_channel_above_the_limit_abstains(self):
        for gains in ([MAX_GAIN + 0.01, 1, 1], [1, MAX_GAIN + 0.01, 1], [1, 1, 3.0]):
            obs, rows = colour_observation(self.img, self.pose, BLOCK, PX, gains=np.array(gains))
            self.assertEqual((obs.occupied, obs.occluded, rows), ({}, set(), []), gains)

    def test_no_gains_given_changes_nothing(self):
        obs, _ = colour_observation(self.img, self.pose, BLOCK, PX)
        self.assertTrue(obs.occupied)

    def test_too_dim_is_any_channel_above_the_limit(self):
        self.assertFalse(too_dim(np.array([MAX_GAIN] * 3)))
        self.assertTrue(too_dim(np.array([1.0, 1.0, MAX_GAIN + 0.0001])))
        self.assertFalse(too_dim(None))


class YellowWitnessTests(unittest.TestCase):
    """Nov 1 night: the shape check saw the yellow wire (score 0.95) and colour never did. Real insulation under the lamp
    reads H 11-20 (median 16, S ~150, V ~240 after paper normalization); the old range was H 20-35. Truth by
    eye; the shape check's terminals are from the cached responses on the original PNGs (docs/PERF.md has no part in this)."""
    FRAMES = {   # fixture -> (truth, the shape check's terminals from the cache)
        "nov1_234824_yellow_t8.jpg": {"T1": "red wire", "T4": "blue wire", "T8": "yellow wire"},
        "nov1_235050_yellow_t7.jpg": {"T1": "red wire", "T4": "blue wire", "T7": "yellow wire"},
        "nov1_235101_yellow_t8.jpg": {"T1": "red wire", "T4": "blue wire", "T8": "yellow wire"},
    }

    def prepared(self, name):
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.vision.rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
        _, H_board2img = _fit(_gray(img), BOARD)
        norm, gains, _ = normalize_paper(warp_board(img, H_board2img, BOARD, PX), PX)
        return norm, find_block(norm, PX, BOARD, BLOCK), gains

    def test_colour_reads_the_yellow_wire_where_the_truth_has_it(self):
        for name, truth in self.FRAMES.items():
            with self.subTest(name=name):
                norm, pose, gains = self.prepared(name)
                obs, _ = colour_observation(norm, pose, BLOCK, PX, gains=gains)
                self.assertEqual({s: o.part for s, o in obs.occupied.items()}, truth)

    def test_colour_agrees_with_shape_on_yellow_t8(self):
        from assemvio.crosscheck import disagreements
        from assemvio.observe import Observation, Seen
        norm, pose, gains = self.prepared("nov1_234824_yellow_t8.jpg")
        shape = Observation({"T1": Seen("red wire", 0), "T4": Seen("blue wire", 0), "T8": Seen("yellow wire", 0)}, set())
        colour, _ = colour_observation(norm, pose, BLOCK, PX, gains=gains)
        self.assertEqual(disagreements(shape, colour), [])

    def test_yellow_insulation_pixels_are_yellow_not_red(self):
        # measured on the three fixtures: yellow H 11-20, median 16; red H 0-3 or 174-179
        px = lambda h: np.array([[[h, 150, 240]]], np.uint8)
        for h in (10, 12, 16, 20, 24, 30):
            with self.subTest(h=h):
                self.assertTrue(colour_mask(px(h), "yellow")[0, 0])
                self.assertFalse(colour_mask(px(h), "red")[0, 0])
                self.assertEqual(classify_color(px(h)[0, 0]), "yellow")
        for h in (0, 3, 9, 175):
            with self.subTest(red=h):
                self.assertFalse(colour_mask(np.array([[[h, 150, 200]]], np.uint8), "yellow")[0, 0])

    def test_the_green_block_body_is_not_yellow(self):
        # the block reads H 43-87 (1st-99th percentile over every saved frame)
        for h in (43, 53, 72, 87):
            self.assertFalse(colour_mask(np.array([[[h, 150, 110]]], np.uint8), "yellow")[0, 0])


class CyanLampTests(unittest.TestCase):
    """Dec 22 audit: under the cyan lamp only red needed a gain of 2.22-2.42 (blue and green ~1.3-1.7), so the
    old limit of 2.2 silenced colour on four real photos. RealPhotoTests don't pass gains, so they never saw it."""
    CLEAN = ("oct29_144847.png", "oct29_145116.png")      # truth: red T3, blue T4
    SMEARED = RealPhotoTests.BLURRED                     # colour misreads red as T2 at any light limit (known bug)

    def prepared(self, name, dim=1.0):
        from assemvio.normalize import normalize_paper, warp_board
        from assemvio.vision.rig import _fit, _gray
        img = cv2.imread(str(ROOT / "test_photos" / name), cv2.IMREAD_COLOR)
        _, H_board2img = _fit(_gray(img), BOARD)
        warped = np.rint(warp_board(img, H_board2img, BOARD, PX) * dim).astype(np.uint8)
        norm, gains, _ = normalize_paper(warped, PX)
        return colour_observation(norm, find_block(norm, PX, BOARD, BLOCK), BLOCK, PX, gains=gains)[0], gains

    def verdict(self, first, colour, expected):
        from assemvio.crosscheck import CrossCheckVerifier, Look
        from assemvio.observe import Observation, Seen
        from assemvio.plan import Plan
        plan = Plan.from_dict({"steps": [{"id": 1, "instruction": "x", "verification": "visual", "place": [
            {"slot": s, "part": p} for s, p in expected.items()]}]}, BOARD)
        return CrossCheckVerifier(plan, 0).update(
            Look(Observation({s: Seen(p, 0) for s, p in first.items()}, set()), colour)).state

    TRUTH = {"T3": "red wire", "T4": "blue wire"}

    def test_every_labelled_photo_reads_right_with_its_own_gains(self):
        import json
        truth = json.loads((ROOT / "test_photos" / "truth.json").read_text())
        names = [n for n in truth if (ROOT / "test_photos" / n).is_file() and n not in self.SMEARED]
        self.assertEqual(len(names), 14)
        for name in names:
            with self.subTest(name=name):
                obs, _ = self.prepared(name)
                self.assertEqual({s: o.part for s, o in obs.occupied.items()}, truth[name])

    def test_a_right_build_now_passes(self):
        for name in self.CLEAN:
            with self.subTest(name=name):
                self.assertEqual(self.verdict(self.TRUTH, self.prepared(name)[0], self.TRUTH), "PASS")

    def test_a_wrong_wire_never_passes_even_if_the_first_witness_says_it_is_right(self):
        wrong = ({"T3": "blue wire", "T4": "red wire"}, {"T2": "red wire", "T4": "blue wire"},
                 {"T3": "red wire", "T5": "blue wire"}, {"T3": "yellow wire", "T4": "blue wire"})
        for name in self.CLEAN:
            colour = self.prepared(name)[0]
            for plan in wrong:
                with self.subTest(name=name, plan=plan):
                    self.assertNotEqual(self.verdict(plan, colour, plan), "PASS")      # fooled first witness
                    self.assertNotEqual(self.verdict(self.TRUTH, colour, plan), "PASS")   # honest one

    def test_the_smeared_photos_still_do_not_pass(self):
        for name in self.SMEARED:
            with self.subTest(name=name):
                self.assertEqual(self.verdict(self.TRUTH, self.prepared(name)[0], self.TRUTH), "VERIFYING")

    def test_real_photos_darkened_past_the_limit_still_abstain(self):
        for name in self.CLEAN:
            with self.subTest(name=name):
                obs, gains = self.prepared(name, dim=0.85)
                self.assertGreater(gains.max(), MAX_GAIN)
                self.assertEqual(obs.occupied, {})
