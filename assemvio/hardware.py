"""The terminal list: TERMINALS = ("T1", ..., "Tn") from config/terminal_block.json's hole count.

The one place the number of terminals comes from. Plans (plan.validate_plan), perception (block.assign),
the overlays (vision.photo, vision.mentor_view), answers (answer.guard) and evaluation (blind_eval) read
hardware.TERMINALS when they run, so a block with a different count changes all of them at once.
"""
import json
from pathlib import Path

TERMINAL_BLOCK_JSON = Path(__file__).resolve().parent.parent / "config" / "terminal_block.json"


def load_terminals(path=TERMINAL_BLOCK_JSON):
    """("T1", ..., "Tn") for the block described in path."""
    holes = int(json.loads(Path(path).read_text())["holes"])
    return tuple(f"T{i}" for i in range(1, holes + 1))


def load_shape_min_score(path=TERMINAL_BLOCK_JSON):
    """the shape-check strips scoring under this make their terminal UNSURE (crosscheck). 0.5 if the config has none."""
    return float(json.loads(Path(path).read_text()).get("shape_min_score", 0.5))


TERMINALS = load_terminals()
SHAPE_MIN_SCORE = load_shape_min_score()
