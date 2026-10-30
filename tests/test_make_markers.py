"""Printable marker sheet: right dictionary and ids, true millimetres, and a PDF that prints at scale."""
import re
import tempfile
import unittest
import zlib
from pathlib import Path

import cv2
import numpy as np

from assemvio.board import ARUCO_DICT, Board
from assemvio.vision.markers import DPI, build_page, write_pdf

CONFIG = Path(__file__).resolve().parent.parent / "config" / "board.json"
PX_PER_MM = DPI / 25.4


def dark_runs(row):
    """Centers (px) of each run of dark pixels along one image row."""
    dark = np.concatenate([[False], row < 128, [False]])
    edges = np.flatnonzero(np.diff(dark.astype(np.int8)))
    return [(s + e - 1) / 2 for s, e in zip(edges[::2], edges[1::2])]


def marker_sides(img):
    """{id: mean side length in px} for every detected marker."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT))
    corners, ids, _ = det.detectMarkers(img)
    if ids is None:
        return {}
    return {int(i): float(np.mean(np.linalg.norm(np.roll(c[0], -1, axis=0) - c[0], axis=1)))
            for c, i in zip(corners, ids.ravel())}


class MakeMarkersTest(unittest.TestCase):
    def test_letter_page_at_300_dpi(self):
        img, _ = build_page(size_mm=30)
        self.assertEqual(DPI, 300)
        self.assertEqual(img.shape, (3300, 2550))   # 11 x 8.5 in
        self.assertEqual(set(np.unique(img)), {0, 255})   # pure black/white: prints crisp, 1-bit PDF

    def test_default_size_comes_from_board_config(self):
        # The homography trusts marker_size_mm in board.json, so the sheet must print that size.
        img, _ = build_page()
        sides = marker_sides(img)
        self.assertEqual(sorted(sides), [0, 1, 2, 3])
        for side in sides.values():
            self.assertAlmostEqual(side, Board.load(CONFIG).marker_size_mm * PX_PER_MM, delta=1.5)

    def test_size_override(self):
        sides = marker_sides(build_page(size_mm=50)[0])
        self.assertEqual(sorted(sides), [0, 1, 2, 3])
        for side in sides.values():
            self.assertAlmostEqual(side, 50 * PX_PER_MM, delta=1.5)

    def test_ruler_ticks_are_true_millimetres(self):
        img, layout = build_page(size_mm=30)
        x0, y, length = layout["ruler_x0"], layout["ruler_y"], layout["ruler_mm"]
        span = img[:, x0 - 20: x0 + round(length * PX_PER_MM) + 20]
        minor = dark_runs(span[y + round(1 * PX_PER_MM)])   # every tick reaches 1 mm down
        major = dark_runs(span[y + round(4 * PX_PER_MM)])   # only the 10 mm ticks reach 4 mm
        self.assertEqual(len(minor), length + 1)
        self.assertEqual(len(major), length // 10 + 1)
        # Measured on the drawn pixels end to end, so rounding can't hide a wrong scale.
        self.assertAlmostEqual(minor[-1] - minor[0], length * PX_PER_MM, delta=1.0)
        self.assertAlmostEqual(major[-1] - major[0], length * PX_PER_MM, delta=1.0)
        self.assertTrue(np.all(np.abs(np.diff(minor) - PX_PER_MM) < 1.0))

    def test_pdf_is_letter_size_and_lossless(self):
        img, _ = build_page(size_mm=30)
        with tempfile.TemporaryDirectory() as d:
            data = write_pdf(img, Path(d) / "board_markers.pdf").read_bytes()
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
        self.assertEqual((float(box[1]), float(box[2])), (612.0, 792.0))   # 8.5 x 11 in
        self.assertNotIn(b"DCTDecode", data)   # no JPEG: it would soften marker edges
        # Decode the image stream back and compare pixel for pixel.
        m = re.search(rb"/Width (\d+) /Height (\d+).*?/Length (\d+) >>\nstream\n", data, re.S)
        w, h, n = (int(v) for v in m.groups())
        bits = np.frombuffer(zlib.decompress(data[m.end(): m.end() + n]), np.uint8).reshape(h, -1)
        back = np.where(np.unpackbits(bits, axis=1)[:, :w] == 1, 255, 0).astype(np.uint8)
        self.assertTrue(np.array_equal(back, img))

    def test_pdf_xref_offsets_point_at_objects(self):
        # A wrong xref makes some viewers "repair" the file, and some refuse to print it.
        with tempfile.TemporaryDirectory() as d:
            data = write_pdf(build_page(size_mm=30)[0], Path(d) / "m.pdf").read_bytes()
        start = int(re.search(rb"startxref\n(\d+)", data)[1])
        self.assertTrue(data[start:].startswith(b"xref"))
        entries = re.findall(rb"(\d{10}) 00000 n \n", data)
        self.assertGreater(len(entries), 0)
        for k, off in enumerate(entries, start=1):
            self.assertTrue(data[int(off):].startswith(f"{k} 0 obj".encode()), k)


if __name__ == "__main__":
    unittest.main()
