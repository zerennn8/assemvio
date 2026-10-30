"""Mentor demo: the voice says each step, n = "done, check it", r = "say that again", ? = type a question
(Muse Spark answers from the last look; Enter asks, Esc cancels), q / Esc quits.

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
import numpy as np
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
from scripts.perceive_photo import SEG_PX_PER_MM, answer_crop, draw_terminal_debug, perceive  # noqa: E402

DEFAULT_PLAN = ROOT / "config" / "plan_demo.json"
SHOW_W = 960
log = logging.getLogger("knowforge.mentor")


def draw_block(out, view, block, scale):
    """The detected block body (outline) and T1..Tn at each hole, projected into the shown frame: green when
    the block's ends held up, red with "holes not sure" when they didn't. So a shifted numbering is visible
    before n is pressed (builder, Oct 29). The pose is the gate's (2 px/mm): it may sit ~1 mm off the check's."""
    pose, H = view.pose, view.H
    px = lambda pts: np.round(cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H)
                              .reshape(-1, 2) * scale).astype(np.int32)
    color = (0, 220, 0) if pose.ok else (0, 0, 255)
    L, D = pose.length_mm, pose.depth_mm
    body = [pose.p0, pose.p0 + L * pose.u, pose.p0 + L * pose.u - D * pose.n, pose.p0 - D * pose.n]
    cv2.polylines(out, [px(body)], True, color, 1, cv2.LINE_AA)
    for i in range(1, block.holes + 1):
        c = pose.hole_center(i, block)
        (a, b), (lx, ly) = px([c, c + 2 * pose.n]), px([c + 4 * pose.n])[0]
        cv2.line(out, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(f"T{i}", cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(out, f"T{i}", (lx - tw // 2, ly + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if not pose.ok:
        x, y = px([pose.p0 - (D + 3) * pose.n])[0]
        cv2.putText(out, "holes not sure", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def render(frame, view, mentor, status, typing=None, block=None):
    """The frame at SHOW_W wide with the block's hole labels, and lines on top: the step, the gate, the budget,
    and the question being typed."""
    scale = SHOW_W / frame.shape[1]
    out = cv2.resize(frame, (SHOW_W, max(1, round(frame.shape[0] * scale))))
    if block is not None and view.pose is not None and view.H is not None:
        draw_block(out, view, block, scale)
    lines = [mentor.status, f"view: {view.reason}",
             f"{status()}   n = check   r = repeat   ? = ask   q = quit"]
    if typing is not None:
        lines.append(f"Q: {typing}_   (Enter = ask, Esc = cancel)")
    cv2.rectangle(out, (0, 0), (SHOW_W, 26 * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        color = (0, 255, 0) if i == 1 and view.ready else (0, 255, 255) if i == 3 else (255, 255, 255)
        cv2.putText(out, text, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    draw_message(out, getattr(mentor, "message", ""))
    return out


MSG_SCALE, MSG_THICK = 1.4, 3   # ~30 px tall caps at SHOW_W: readable from arm's length, unlike the 0.6 status


def draw_message(out, text):
    """The last words said, big, white on a black band across the bottom, word-wrapped to the window."""
    if not text:
        return
    font, lines = cv2.FONT_HERSHEY_SIMPLEX, [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if cv2.getTextSize(trial, font, MSG_SCALE, MSG_THICK)[0][0] <= out.shape[1] - 20 or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    line_h = cv2.getTextSize("Ag", font, MSG_SCALE, MSG_THICK)[0][1] + 20
    top = out.shape[0] - line_h * len(lines) - 10
    cv2.rectangle(out, (0, top), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, top + line_h * (i + 1) - 10), font, MSG_SCALE, (255, 255, 255), MSG_THICK,
                    cv2.LINE_AA)


ENTER, ESC, BACKSPACE = (10, 13), 27, 8


def run(cap, gate, mentor, show, key, status, on_typing=None):
    """Frame loop. Each frame is assessed and offered to the mentor, then shown; then one key is read.
    '?' (or '/') starts a typed question: printable keys are text (q and n too), Backspace deletes, Enter
    asks it (mentor.ask), Esc drops it. Returns 0 on q / Esc, 1 if the camera stops."""
    commands = {ord("n"): "n", ord("r"): "r"}
    typing = None   # the question so far, or None when not typing
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            log.info("camera stopped delivering frames")
            return 1
        view = gate.assess(frame)
        mentor.frame(frame, view)   # blocks while it speaks and SAM runs
        if typing is not None and on_typing:
            on_typing(typing)
        show(render(frame, view, mentor, status, typing, block=getattr(gate, "block", None)))
        k = key()
        if typing is not None:
            if k in ENTER:
                if typing.strip():
                    mentor.ask(typing.strip())   # blocks while Spark answers and the answer is spoken
                typing = None
            elif k == ESC:
                typing = None
            elif k == BACKSPACE:
                typing = typing[:-1]
            elif 32 <= k <= 126:
                typing += chr(k)
            continue
        if k in (ord("q"), ESC):
            return 0
        if k in (ord("?"), ord("/")):   # / is ? without shift
            typing = ""
        elif k in commands:
            mentor.key(commands[k])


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
    from knowforge.tts_piper import speak   # Piper if voices/ has a model, else the pyttsx3 voice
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
        return Look(obs, colour, answer_crop(norm, pose, block, SEG_PX_PER_MM))

    try:
        cap = open_camera(cam)
    except RigError as e:
        print(f"FAIL: {e}")
        return 1
    mentor = Mentor(plan, perceive=check, speak=speak, cue=tick)
    print(f"{status()}. n = step done, check it; r = repeat; ? = ask (type, Enter); q = quit.")
    mentor.start()
    try:
        return run(cap, ViewGate(board, block), mentor, show=lambda img: cv2.imshow("Knowforge mentor", img),
                   key=lambda: cv2.waitKey(1) & 0xFF, status=status)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
