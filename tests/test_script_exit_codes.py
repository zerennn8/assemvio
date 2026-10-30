"""Validation scripts (eval, bench, check) exit 1 when a required check fails, 0 otherwise. Run as subprocesses,
the way a shell or CI sees them. No camera, no network: the kill switch is 0 in every child."""
import csv
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run(script, *args, **env):
    child = dict(os.environ, ASSEMVIO_API_MAX_CALLS="0", **env)
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], cwd=ROOT, env=child,
                          capture_output=True, text=True, timeout=300)


class ExitCodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write_log(self, rows):
        path = self.dir / "eval.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "step", "placed", "truth", "verdict", "time_s"])
            w.writerows(rows)
        return path

    def test_check_rig_fails_on_a_frame_with_no_markers(self):
        blank = self.dir / "blank.png"
        cv2.imwrite(str(blank), np.full((200, 200), 255, np.uint8))
        self.assertEqual(run("check_rig.py", blank).returncode, 1)

    def test_blind_eval_summary_passes_on_a_good_log(self):
        path = self.write_log([["2026-11-02T10:00:00", 1, "red wire@T2", "red wire@T2", "PASS", 3.0]])
        self.assertEqual(run("blind_eval.py", "summary", path).returncode, 0)

    def test_blind_eval_summary_fails_on_an_empty_log(self):
        r = run("blind_eval.py", "summary", self.write_log([]))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_blind_eval_summary_fails_on_an_unknown_verdict(self):
        path = self.write_log([["2026-11-02T10:00:00", 1, "red wire@T2", "red wire@T2", "MAYBE", 3.0]])
        r = run("blind_eval.py", "summary", path)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_blind_eval_summary_fails_on_a_missing_log(self):
        self.assertEqual(run("blind_eval.py", "summary", self.dir / "nope.csv").returncode, 1)

    def test_tts_bench_fails_without_a_piper_model(self):
        r = run("tts_bench.py", "--repeat", "1", ASSEMVIO_PIPER_MODEL=str(self.dir / "missing.onnx"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    @unittest.skipUnless(importlib.util.find_spec("meta_sam_parser") and (ROOT / "test_photos" / "01_baseline.png").is_file(),
                         "needs meta_sam_parser and test_photos/01_baseline.png")
    def test_spark_check_fails_when_spark_cannot_answer(self):
        # empty Spark cache + kill switch 0: no answer comes back, so the pass checks fail
        r = run("spark_check.py", "--max-calls", "0", "--cache-dir", self.dir / "spark")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
