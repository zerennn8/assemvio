"""assemvio/capture.py: capture names are YYYYMMDD-HHMMSS-<6 hex>-s<step>.png and never overwrite."""
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from assemvio import capture

NAME = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}-s\d+\.png$")


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.frame = np.zeros((4, 4, 3), np.uint8)

    def test_name_format(self):
        path = capture.save_capture(self.dir, self.frame, step=3)
        self.assertRegex(path.name, NAME)
        self.assertTrue(path.name.endswith("-s3.png"))
        self.assertEqual(cv2.imread(str(path)).shape, (4, 4, 3))

    def test_100_rapid_saves_give_100_files(self):
        paths = {capture.save_capture(self.dir, self.frame, step=1) for _ in range(100)}
        self.assertEqual((len(paths), len(list(self.dir.glob("*.png")))), (100, 100))

    def test_a_name_clash_never_overwrites(self):
        first = capture.save_capture(self.dir, self.frame, step=2)
        hex_part = first.name.split("-")[2]
        white = np.full((4, 4, 3), 255, np.uint8)
        with mock.patch.object(capture.secrets, "token_hex", side_effect=[hex_part, "abcdef"]), \
                mock.patch.object(capture.time, "strftime", return_value="-".join(first.name.split("-")[:2])):
            second = capture.save_capture(self.dir, white, step=2)
        self.assertNotEqual(first, second)
        self.assertEqual(int(cv2.imread(str(first)).max()), 0)     # the first frame is untouched


if __name__ == "__main__":
    unittest.main()
