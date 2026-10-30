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
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/make_markers.py` finds the package
from assemvio.board import Board  # noqa: E402
from assemvio.vision.markers import CONFIG, DPI, PAPERS_MM, build_page, write_pdf  # noqa: E402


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
