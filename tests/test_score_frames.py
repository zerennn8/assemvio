"""scripts/score_frames.py: the P2-9 scorer on the committed frames only (colour witness, no shape check, no API)."""
import unittest

from assemvio import hardware
from scripts import score_frames


class CommittedFramesTests(unittest.TestCase):
    def test_every_committed_frame_in_truth_scores_every_terminal(self):
        frames = score_frames.score_committed()
        self.assertGreater(len(frames), 0)
        self.assertTrue(all(not name.startswith("example_") for name in frames))   # placeholders have no photo
        for name, outcome in frames.items():
            self.assertEqual(list(outcome), list(hardware.TERMINALS), name)

    def test_main_prints_the_table(self):
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(score_frames.main([]), 0)
        for word in ("missed", "wrong", "extra", "unsure", "01_baseline.png"):
            self.assertIn(word, out.getvalue())


if __name__ == "__main__":
    unittest.main()
