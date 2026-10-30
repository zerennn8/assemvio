"""A 170 x 170 mm test board centred on a letter page: ArUco ids 0-3 in its corners, strip body, six
labeled zones T1-T6, a battery park, a 100 mm ruler.

    python scripts/make_paper_board.py    # markers/paper_board.pdf + config/board_paper.json

Board mm start at the board's top-left corner, which sits at BOARD_ORIGIN_MM on the page; the scale is
1:1. Print at 100% / "Actual size", lay a real ruler on the printed 100 mm one, and tape the page flat.
The config is written from the same numbers as the page, so the two can't drift; edit the constants
here, not the JSON.
"""
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/make_paper_board.py` finds the packages
from assemvio.vision.markers import DPI, write_pdf  # noqa: E402
from assemvio.vision.paper_board import CONFIG, board_dict, build_page  # noqa: E402


def main():
    img, _ = build_page()
    pdf = write_pdf(img, ROOT / "markers" / "paper_board.pdf")
    CONFIG.write_text(json.dumps(board_dict(), indent=2) + "\n")
    print(f"wrote {pdf} (letter, {DPI} dpi) and {CONFIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
