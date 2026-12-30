"""assemvio/hardware.py: TERMINALS (T1..Tn from config/terminal_block.json) is the one terminal list.

A fixture with a different count must change every consumer: plans, perception, overlay, answers, evaluation.
"""
import re
import unittest
from pathlib import Path
from unittest import mock

from numpy import array, eye, uint8, zeros

from assemvio import hardware

ROOT = Path(__file__).resolve().parent.parent
FIVE = ROOT / "tests" / "fixtures" / "hardware" / "terminal_block_5.json"


def five():
    return mock.patch.object(hardware, "TERMINALS", hardware.load_terminals(FIVE))


class TerminalsTests(unittest.TestCase):
    def test_default_is_t1_to_t8_from_the_config(self):
        self.assertEqual(hardware.TERMINALS, tuple(f"T{i}" for i in range(1, 9)))

    def test_the_fixture_has_five(self):
        self.assertEqual(hardware.load_terminals(FIVE), ("T1", "T2", "T3", "T4", "T5"))

    def test_assemvio_block_picks_another_connector_file(self):
        self.assertEqual(hardware.block_json({}).name, "terminal_block.json")
        self.assertEqual(hardware.block_json({"ASSEMVIO_BLOCK": "terminal_block_2.json"}),
                         ROOT / "config" / "terminal_block_2.json")
        self.assertEqual(hardware.block_json({"ASSEMVIO_BLOCK": str(FIVE)}), FIVE)

    def test_block_and_terminals_come_from_the_same_file(self):
        from assemvio import block
        self.assertEqual(block.BLOCK_CONFIG, hardware.TERMINAL_BLOCK_JSON)

    def test_plans(self):
        from assemvio.plan import validate_plan
        plan = {"steps": [{"id": 1, "instruction": "", "verification": "visual",
                           "place": [{"slot": "T7", "part": "red wire"}]}]}
        self.assertEqual(validate_plan(plan), [])
        with five():
            self.assertTrue(validate_plan(plan))

    def test_perception(self):
        from assemvio.block import Block, BlockPose, assign
        block = Block.load()
        pose = BlockPose(zeros(2), array([1.0, 0.0]), array([0.0, 1.0]), 43.0, 18.0, 0.0, None)
        hole7 = (block.hole1_mm + 6 * block.pitch_mm, 3.0)
        self.assertEqual(assign(hole7, pose, block, 15.0)[0], "T7")
        with five():
            self.assertIsNone(assign(hole7, pose, block, 15.0)[0])   # past the last hole of a 5-hole block

    def overlay(self, module):
        from assemvio.block import Block, BlockPose
        if module == "photo":
            from assemvio.vision import photo
        from assemvio.vision import mentor_view
        pose = BlockPose(array([20.0, 20.0]), array([1.0, 0.0]), array([0.0, 1.0]), 43.0, 18.0, 0.0, None)
        block = Block.load()

        def labels(draw):
            got = []
            with mock.patch("cv2.putText", side_effect=lambda img, text, *a, **k: got.append(text)):
                draw()
            return [t for t in got if re.fullmatch(r"T\d+", t)]

        img = zeros((200, 200, 3), uint8)
        view = mock.Mock(pose=pose, H_board2img=eye(3))
        draw = ((lambda: photo._draw_block(img, pose, block, 2)) if module == "photo"
                else (lambda: mentor_view.draw_block(img, view, block, 1.0)))
        self.assertEqual(labels(draw), [f"T{i}" for i in range(1, 9)])
        with five():
            self.assertEqual(labels(draw), ["T1", "T2", "T3", "T4", "T5"])

    def test_overlay_live_view(self):
        self.overlay("mentor_view")

    def test_overlay_photo_debug(self):
        self.overlay("photo")

    def test_answers(self):
        from assemvio.answer import guard
        ctx = {"step": {"id": 1, "place": {}}, "expected": {}, "observed": None, "verdict": None}
        self.assertEqual(guard("Terminal 7 is empty.", ctx), "Terminal 7 is empty.")
        with five():
            self.assertEqual(guard("Terminal 7 is empty.", ctx), "not sure")

    def test_evaluation(self):
        from assemvio.blind_eval import score_frame
        self.assertEqual(len(score_frame({}, {})), 8)
        with five():
            self.assertEqual(list(score_frame({}, {})), ["T1", "T2", "T3", "T4", "T5"])

    def test_no_other_hard_coded_terminal_count(self):
        pattern = re.compile(r"\bT8\b|range\(\s*8\s*\)|range\(\s*1\s*,\s*9\s*\)")
        for path in list((ROOT / "assemvio").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                self.assertIsNone(pattern.search(code), f"{path.relative_to(ROOT)}:{n}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
