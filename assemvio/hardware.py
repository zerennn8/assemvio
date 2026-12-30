"""The terminal list: TERMINALS = ("T1", ..., "Tn") from config/terminal_block.json's hole count.

The one place the number of terminals comes from. Plans (plan.validate_plan), perception (block.assign),
the overlays (vision.photo, vision.mentor_view), answers (answer.guard) and evaluation (blind_eval) read
hardware.TERMINALS when they run, so a block with a different count changes all of them at once.
"""
import json
from pathlib import Path

from . import config_env

CONFIG = Path(__file__).resolve().parent.parent / "config"


def block_json(environ=None):
    """The connector's file: config/terminal_block.json (8 holes), or the one ASSEMVIO_BLOCK names (a file in config/,
    or a full path). Read once, at import, so set it in the shell before starting; .env is not loaded yet then."""
    return CONFIG / config_env.get("ASSEMVIO_BLOCK", "terminal_block.json", environ)


TERMINAL_BLOCK_JSON = block_json()


def load_terminals(path=TERMINAL_BLOCK_JSON):
    """("T1", ..., "Tn") for the block described in path."""
    holes = int(json.loads(Path(path).read_text())["holes"])
    return tuple(f"T{i}" for i in range(1, holes + 1))


def load_shape_min_score(path=TERMINAL_BLOCK_JSON):
    """the shape-check strips scoring under this make their terminal UNSURE (crosscheck). 0.5 if the config has none."""
    return float(json.loads(Path(path).read_text()).get("shape_min_score", 0.5))


def wire_model_json(path=TERMINAL_BLOCK_JSON):
    """The connector's fitted wire model (bayes.py), a file in config/; None if its config names none."""
    name = json.loads(Path(path).read_text()).get("wire_model")
    return CONFIG / name if name else None


def load_min_markers(path=TERMINAL_BLOCK_JSON):
    """How many corner markers a check needs; None (the default) is all of them. See shape.BOUNDARY_3."""
    return json.loads(Path(path).read_text()).get("min_markers")


def load_seat_gap(path=TERMINAL_BLOCK_JSON):
    """Bare paper between the block's face and a wire's plug, in mm, from which the wire counts as not pushed in
    (shape.seat_gaps). None (the default): this connector isn't checked for it."""
    return json.loads(Path(path).read_text()).get("seat_gap_mm")


TERMINALS = load_terminals()
MIN_MARKERS = load_min_markers()
SHAPE_MIN_SCORE = load_shape_min_score()
SEAT_GAP_MM = load_seat_gap()
