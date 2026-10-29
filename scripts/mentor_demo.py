"""Mentor demo: the voice says each step, n = "done, check it", ? = "say that again", q / Esc quits.

    python scripts/mentor_demo.py [--plan config/plan_demo.json] [--cam N] [--prompts wire]

Camera index, size, exposure and zoom come from config/camera.json (as check_rig.py --live). On n, the next
frame that is still for 1 s, shows all four markers and has no hand goes to SAM 3.1 (knowforge/mentor.py's
ViewGate), through the same path as perceive_photo.py: one paid call per prompt, cached, counted in the
shared daily ledger (MAX_API_CALLS in .env). Every checked frame and its wire-end debug image are saved to
frames/ (gitignored) so a wrong verdict can be traced afterwards.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from knowforge.block import Block  # noqa: E402
from knowforge.colour import colour_observation  # noqa: E402
from knowforge.crosscheck import Look  # noqa: E402
from knowforge.board import Board  # noqa: E402
from knowforge.budget import BUDGET_ENV, DailyBudget  # noqa: E402
from knowforge.mentor import Mentor, ViewGate  # noqa: E402
from knowforge.plan import Plan  # noqa: E402
from scripts.camera_settings import CAMERA_CONFIG, load_camera_json  # noqa: E402
from scripts.check_rig import DEFAULT_CONFIG, PHOTO_DIR, RigError, open_camera  # noqa: E402
from scripts.perceive_photo import SEG_PX_PER_MM, draw_terminal_debug, perceive  # noqa: E402

DEFAULT_PLAN = ROOT / "config" / "plan_demo.json"
SHOW_W = 960
log = logging.getLogger("knowforge.mentor")


def render(frame, view, mentor, status):
    """The frame at SHOW_W wide with three lines on top: the step, the gate, the budget."""
    scale = SHOW_W / frame.shape[1]
    out = cv2.resize(frame, (SHOW_W, max(1, round(frame.shape[0] * scale))))
    lines = [mentor.status, f"view: {view.reason}", f"{status()}   n = check   ? = repeat   q = quit"]
    cv2.rectangle(out, (0, 0), (SHOW_W, 26 * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        color = (0, 255, 0) if i == 1 and view.ready else (255, 255, 255)
        cv2.putText(out, text, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return out


def run(cap, gate, mentor, show, key, status):
    """Frame loop. Each frame is assessed and offered to the mentor, then shown; then one key is read.
    Returns 0 on q / Esc, 1 if the camera stops."""
    keys = {ord("n"): "n", ord("?"): "?", ord("/"): "?"}   # / is ? without shift
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            log.info("camera stopped delivering frames")
            return 1
        view = gate.assess(frame)
        mentor.frame(frame, view)   # blocks while it speaks and SAM runs
        show(render(frame, view, mentor, status))
        k = key()
        if k in (ord("q"), 27):
            return 0
        if k in keys:
            mentor.key(keys[k])


def main(argv):
    ap = argparse.ArgumentParser(prog="mentor_demo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--cam", type=int, help="camera index (default: camera.json's)")
    ap.add_argument("--prompts", nargs="+", default=["wire"], help="SAM prompts, one paid call each per check")
    args = ap.parse_args(argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    load_dotenv(ROOT / ".env")   # the same budget SamClient reads; shown in the window
    budget = DailyBudget(int(os.environ.get(BUDGET_ENV, 0) or 0))
    status = lambda: f"SAM calls today {budget.used}/{budget.max_calls}"
    board, block = Board.load(args.config), Block.load()
    plan = Plan.load(args.plan, board)
    cam = args.cam if args.cam is not None else load_camera_json(CAMERA_CONFIG).get("camera", 0)
    from knowforge.voice import speak   # after the camera args are parsed: pyttsx3 loads slowly
    from knowforge.voice.cue import prewarm, tick
    prewarm()   # opens the audio device now, not on the first tick

    def check(frame):
        stem = f"mentor_{time.strftime('%Y%m%d-%H%M%S')}_step{mentor.step.id}"
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(PHOTO_DIR / f"{stem}.png"), frame)
        obs, rows, norm, _, pose = perceive(frame, board, args.prompts, block=block)
        log.info("  %s", pose)
        cv2.imwrite(str(PHOTO_DIR / f"{stem}_ends.png"),
                    draw_terminal_debug(norm, pose, block, rows, SEG_PX_PER_MM))
        for r in rows:
            log.info("  %s (score %.2f): terminal %s, %s mm in front", r["part"], r["score"], r["zone"] or "none",
                     "n/a" if r["dist_mm"] is None else f"{r['dist_mm']:.1f}")
        colour, colour_rows = colour_observation(norm, pose, block, SEG_PX_PER_MM)   # same frame, no API call
        for r in colour_rows:
            log.info("  colour: %s -> terminal %s, %.1f mm in front, %.0f mm2", r["part"], r["terminal"] or "none",
                     r["dist_mm"], r["area_mm2"])
        log.info("  saved %s.png and _ends.png; %s", stem, status())
        return Look(obs, colour)

    try:
        cap = open_camera(cam)
    except RigError as e:
        print(f"FAIL: {e}")
        return 1
    mentor = Mentor(plan, perceive=check, speak=speak, cue=tick)
    print(f"{status()}. n = step done, check it; ? = repeat; q = quit.")
    mentor.start()
    try:
        return run(cap, ViewGate(board, block), mentor, show=lambda img: cv2.imshow("Knowforge mentor", img),
                   key=lambda: cv2.waitKey(1) & 0xFF, status=status)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
