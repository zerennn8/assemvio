"""Replay the saved mentor frames through the old single recheck and through the vote (cache replay, 0 SAM calls).

    python scripts/vote_regression.py

For each frames/mentor_<stamp>_step<N>.png: SAM from cache/sam (a cache miss is skipped: the budget is forced
to 0, so nothing can be paid for), colour from the same frame, then the step-N check of config/plan_demo.json.
  old   Mentor(vote=False): the first look, and for a disagreement one recheck on the same look (still split).
  vote  Mentor(vote=True): the same first look; if SAM and colour disagree, three fresh looks.
Two sources of fresh looks for a disagreement: "same" (the same frame three times: a still scene) and "next"
(the next three saved frames of that step within 120 s, the ones the worker's own re-presses gave).
A frame whose old result is not a disagreement never votes, so its verdict must be identical: that is checked
and any difference is printed. The changed disagreement cases are counted from old result to new.
"""
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

from assemvio.block import Block  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.colour import colour_observation  # noqa: E402
from assemvio.crosscheck import Look  # noqa: E402
from assemvio.mentor import Mentor, View  # noqa: E402
from assemvio.plan import Plan  # noqa: E402
from assemvio.stability import wire_ends  # noqa: E402
from assemvio.vision.photo import SEG_PX_PER_MM, perceive  # noqa: E402

FRAMES = ROOT / "frames"
WINDOW_S = 120


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def stamp_of(path):
    d, t = path.stem.split("_")[1].split("-")
    return int(d) * 1_000_000 + int(t)


def seconds(path):
    t = path.stem.split("_")[1].split("-")
    h, m, s = int(t[1][:2]), int(t[1][2:4]), int(t[1][4:6])
    return (int(t[0]) % 100) * 86400 + h * 3600 + m * 60 + s


def step_of(path):
    return int(path.stem.rsplit("step", 1)[1])


def read_look(path, board, block):
    """The Look for one saved frame, or None if SAM has no cached answer (or the block can't be placed)."""
    info = {}
    try:
        obs, rows, norm, _, pose = perceive(cv2.imread(str(path), cv2.IMREAD_COLOR), board, ["wire"], block=block,
                                         info=info)
    except Exception:
        return None
    colour, colour_rows = colour_observation(norm, pose, block, SEG_PX_PER_MM, gains=info.get("gains"))
    return Look(obs, colour, ends=wire_ends(rows, colour_rows))


def run(plan, k, looks, vote):
    """(first state, final state, extra looks used) for one n press fed these looks in order."""
    clock, calls = Clock(), []
    pending = list(looks)
    spoken = []

    def see(frame):
        calls.append(1)
        return pending.pop(0) if len(pending) > 1 else pending[0]

    m = Mentor(plan, perceive=see, speak=spoken.append, clock=clock, vote=vote)
    m.start()
    m._begin(k)
    states = []
    real_settle = m._settle
    m._settle = lambda look, v: (states.append(v.state), real_settle(look, v))[1]
    m.key("n")
    for _ in range(80):
        clock.t += 0.1
        m.frame("frame", View(True, "clear"))
    return states[0], states[-1], len(calls) - 1


def replay_only():
    """Zero the SAM budget in this process, so a cache miss is refused and nothing can be paid for."""
    for name in ("MAX_API_CALLS", "ASSEMVIO_SAM_MAX"):
        os.environ[name] = "0"


def main():
    replay_only()
    board, block = Board.load(ROOT / "config" / "board_paper.json"), Block.load()
    plan = Plan.load(ROOT / "config" / "plan_demo.json", board)
    paths = sorted((p for p in FRAMES.glob("mentor_*_step*.png")
                    if not p.stem.endswith(("_ends", "_overlay", "_sam"))), key=stamp_of)
    looks = {p: read_look(p, board, block) for p in paths}
    step = lambda p: int(p.stem.rsplit("step", 1)[1])
    usable = [p for p in paths if looks[p] is not None and step(p) <= len(plan.steps)]
    print(f"{len(paths)} saved mentor frames, {len(usable)} with a cached SAM answer and a step in the plan")
    plain, changed, same_kind = Counter(), Counter(), Counter()
    for p in usable:
        k = step(p) - 1
        old = run(plan, k, [looks[p]], vote=False)
        if old[0] != "VERIFYING":
            new = run(plan, k, [looks[p]], vote=True)
            plain[old[0]] += 1
            print(f"never disagreed {p.name} step {step(p)}: {old[1]} -> {new[1]}")
            if new[1] != old[1]:
                print(f"DIFFERENT {p.name}: {old[1]} -> {new[1]}")
            continue
        nxt = [q for q in usable if stamp_of(q) > stamp_of(p) and step(q) == step(p) and 0 < seconds(q) - seconds(p) <= WINDOW_S]
        for name, fresh in (("same", [looks[p]] * 3), ("next", [looks[q] for q in nxt[:3]])):
            if name == "next" and len(fresh) < 3:
                fresh = fresh + [looks[p]] * (3 - len(fresh))   # too few later frames: pad with the same look
            new = run(plan, k, [looks[p]] + fresh, vote=True)
            changed[(name, old[1], new[1])] += 1
            print(f"disagreement {p.name} step {step(p)} [{name}]: old {old[1]} -> vote {new[1]} ({new[2]} extra looks)")
    print(f"\nframes that never disagreed (old first result): {dict(plain)}; verdicts identical unless DIFFERENT above")
    print("disagreement cases, old -> vote:")
    for (name, a, b), n in sorted(changed.items()):
        print(f"  [{name}] {a} -> {b}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
