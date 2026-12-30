"""Compile one fixed narration with the local language model (Ollama), validate it, and print the speed.

    python scripts/compile_once.py

Fixed input, so two runs are comparable: observed {T2: red wire, T3: blue wire} and one narration. It compiles
the narration, merges it with the observed map as learn mode does, runs plan.validate_plan on the result and
prints the plan, the model, the wall time and Ollama's tok/s. Exit 0 = the right plan, 1 = invalid, or
not the job narrated (the model's own plan is compared, before the camera's map fills any gap),
2 = Ollama isn't reachable or doesn't have the model. No camera. Setup: docs/LOCAL_MODEL.md.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assemvio import config_env  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.compile_text import CompileError, compile_plan  # noqa: E402
from assemvio.learn import merge  # noqa: E402
from assemvio.local_llm import LocalModel, LocalModelError  # noqa: E402
from assemvio.plan import PlanError, validate_plan  # noqa: E402
from assemvio.vision.llm_check import same_job  # noqa: E402

OBSERVED = {"T2": "red wire", "T3": "blue wire"}
NARRATION = "red into terminal 2 first, it's power. then blue into terminal 3, ground."
WANTED = {"steps": [{"place": [{"slot": "T2", "part": "red wire"}], "verification": "visual"},
                    {"place": [{"slot": "T3", "part": "blue wire"}], "verification": "visual"}]}


def main(argv=None, post=None):
    """post: the HTTP function for Ollama (tests pass a fake; None = the real requests.post)."""
    config_env.load()
    ask = LocalModel()
    if post is not None:
        ask.post = post
    last = []

    def recording_ask(*a, **k):
        reply = ask(*a, **k)
        last.append(reply)
        return reply

    board = Board.load(ROOT / "config" / "board_paper.json")
    started = time.perf_counter()
    try:
        compiled = compile_plan(NARRATION, board, ask=recording_ask)
    except LocalModelError as e:
        print(f"ERROR: {e}")
        return 2
    except (CompileError, PlanError) as e:
        print(f"FAIL: the model's plan did not validate: {e}")
        return 1
    wall = time.perf_counter() - started
    plan, warnings = merge(OBSERVED, compiled)   # terminals and colours from what was seen, order from the words
    errors = validate_plan(plan)
    print(json.dumps(plan, indent=2))
    for w in warnings:
        print(f"warning: {w}")
    print(f"model: {ask.model}")
    print(f"wall: {wall:.1f} s   {last[-1].tok_per_s:.1f} tok/s")
    if errors:
        print("FAIL: " + "; ".join(errors))
        return 1
    if not same_job(compiled, WANTED):
        print("FAIL: valid, but not the job narrated. The model's own plan:\n" + json.dumps(compiled, indent=2))
        return 1
    print("OK: plan validates and matches the narration")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
