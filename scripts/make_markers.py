"""Printable ArUco board markers (DICT_4X4_50, ids 0-3) with a mm ruler for checking print scale.

    python scripts/make_markers.py                 # markers/board_markers.pdf, size from config/board.json
    python scripts/make_markers.py --size-mm 40    # then set marker_size_mm to 40 in board.json too
    python scripts/make_markers.py --paper a4

Print at 100% / "Actual size". Lay a real ruler along the printed one: if 150 mm on the page isn't
150 mm on your ruler, the printer scaled the page, and every board-mm the homography reports is off
by that factor. Measure a printed marker edge too; board.json's marker_size_mm must match it.
"""
import argparse
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/make_markers.py` finds the package
from knowforge.board import ARUCO_DICT, Board  # noqa: E402

DPI = 300
IDS = (0, 1, 2, 3)
CONFIG = ROOT / "config" / "board.json"
PAPERS_MM = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}
RULER_MM = 150
MARGIN_MM = 15   # most printers can't print the outer ~5 mm; stay well clear
QUIET_MM = 8     # white border kept around each marker when cutting it out (detector needs >= 1 cell)
BLACK, WHITE = 0, 255
FONT = cv2.FONT_HERSHEY_SIMPLEX


def mm(v):
    """Millimetres to whole pixels at DPI."""
    return round(v * DPI / 25.4)


def _text(img, s, x, y, scale=1.2, center=False):
    # OpenCV 5 anti-aliases text even with LINE_8; build_page thresholds the finished page.
    thick = 2 if scale < 1.5 else 3
    if center:
        x -= cv2.getTextSize(s, FONT, scale, thick)[0][0] // 2
    cv2.putText(img, s, (x, y), FONT, scale, BLACK, thick, cv2.LINE_8)


def _ruler(img, x0, y, length_mm=RULER_MM, label_dy_mm=9, caption_dx_mm=0):
    """Baseline at row y, ticks hanging down: 2 mm every mm, 3.5 mm every 5, 5 mm every 10."""
    img[y:y + 2, x0 - 1:x0 + mm(length_mm) + 1] = BLACK
    for i in range(length_mm + 1):
        # Each tick from its exact float position, not by adding a rounded step, so error can't accumulate.
        cx = round(x0 + i * DPI / 25.4)
        length = mm(5) if i % 10 == 0 else mm(3.5) if i % 5 == 0 else mm(2)
        img[y:y + length, cx - 1:cx + 1] = BLACK
        if i % 10 == 0:
            _text(img, str(i), cx, y + mm(label_dy_mm), scale=1.0, center=True)
    _text(img, f"{length_mm} mm: check this against a real ruler", x0 + mm(caption_dx_mm), y + mm(15), scale=1.0)


def _dashed_rect(img, x0, y0, x1, y1, dash=20):
    for x in range(x0, x1, 2 * dash):
        img[y0:y0 + 2, x:min(x + dash, x1)] = BLACK
        img[y1 - 2:y1, x:min(x + dash, x1)] = BLACK
    for y in range(y0, y1, 2 * dash):
        img[y:min(y + dash, y1), x0:x0 + 2] = BLACK
        img[y:min(y + dash, y1), x1 - 2:x1] = BLACK


def build_page(size_mm=None, paper="letter"):
    """Grayscale page (0/255 only) plus the ruler's position in px. size_mm None = board.json's."""
    if size_mm is None:
        size_mm = Board.load(CONFIG).marker_size_mm
    w_mm, h_mm = PAPERS_MM[paper]
    img = np.full((mm(h_mm), mm(w_mm)), WHITE, np.uint8)

    _text(img, f"Knowforge board markers  |  DICT_4X4_50, ids 0-3  |  marker {size_mm:g} mm",
          mm(MARGIN_MM), mm(MARGIN_MM + 5))
    _text(img, "Print at 100% / Actual size (NOT fit to page). Cut on the dashed lines.",
          mm(MARGIN_MM), mm(MARGIN_MM + 12), scale=1.0)

    ruler_x0, ruler_y = mm(MARGIN_MM + 3), mm(MARGIN_MM + 22)
    _ruler(img, ruler_x0, ruler_y)

    # 2 x 2 grid. Each cell: a dashed cut box (marker + quiet zone) with its id underneath.
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    side, box = mm(size_mm), size_mm + 2 * QUIET_MM
    top, pitch = MARGIN_MM + 47, box + 12
    if top + pitch + box + 8 > h_mm - MARGIN_MM or 2 * box + 10 > w_mm - 2 * MARGIN_MM:
        raise ValueError(f"{size_mm:g} mm markers don't fit two by two on {paper}")
    for k, marker_id in enumerate(IDS):
        cx = mm(w_mm * (1 + 2 * (k % 2)) / 4)
        by0 = mm(top + (k // 2) * pitch)
        bx0 = cx - mm(box / 2)
        _dashed_rect(img, bx0, by0, bx0 + mm(box), by0 + mm(box))
        mx, my = cx - side // 2, by0 + mm(QUIET_MM)
        img[my:my + side, mx:mx + side] = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
        _text(img, f"id {marker_id}", cx, by0 + mm(box + 7), center=True)

    # Pure black/white, so the 1-bit PDF is an exact copy of this page. Markers and ticks are already
    # binary; only the text's anti-aliased edges change.
    img = np.where(img < 128, BLACK, WHITE).astype(np.uint8)
    return img, {"ruler_x0": ruler_x0, "ruler_y": ruler_y, "ruler_mm": RULER_MM}


def write_pdf(img, path):
    """One-page PDF whose page is exactly the image at DPI, so "Actual size" prints true millimetres.
    Written by hand (1-bit, Flate) to avoid a dependency and any lossy re-encoding."""
    h, w = img.shape
    data = zlib.compress(np.packbits(img > 127, axis=1).tobytes(), 9)   # DeviceGray 1-bit: 1 = white
    pw, ph = w * 72 / DPI, h * 72 / DPI   # PDF points
    content = f"q {pw:g} 0 0 {ph:g} 0 0 cm /Im0 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:g} {ph:g}] "
        f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>".encode(),
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
        f"/BitsPerComponent 1 /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode()
        + data + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)   # 20 bytes per entry
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-mm", type=float, help="marker edge incl. black border (default: board.json)")
    ap.add_argument("--paper", choices=sorted(PAPERS_MM), default="letter")
    ap.add_argument("--out", type=Path, default=ROOT / "markers" / "board_markers.pdf")
    args = ap.parse_args()

    img, _ = build_page(args.size_mm, args.paper)
    path = write_pdf(img, args.out)
    size = args.size_mm if args.size_mm is not None else Board.load(CONFIG).marker_size_mm
    print(f"wrote {path} ({args.paper}, {DPI} dpi, {size:g} mm markers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
