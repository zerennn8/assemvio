"""Mentor demo: the voice says each step, n = "done, check it", r = "say that again", ? = type a question
(Muse Spark answers from the last look; Enter asks, Esc cancels), L = learn, q / Esc quits.

    python scripts/mentor_demo.py [--plan config/plan_demo.json] [--cam N] [--prompts wire]
    python scripts/mentor_demo.py --plan config/plan_learned.json     (run what L learned, as any plan)
    python scripts/mentor_demo.py --voice     (also listen: "check", "repeat", "confirm", "learn ...", questions)

L (assemvio/learn.py): the expert has built the job; one look (one SAM prompt per allowed wire colour, so at
most 3 paid calls, plus the colour witness), then type what you did and press Enter (one compile call). The
camera decides terminals and colours, the narration the order and a "why" per step. Writes
config/plan_learned.json only if the result validates; never touches plan_demo.json.

Camera index, size, exposure and zoom come from config/camera.json (as check_rig.py --live). On n, the next
frame that is still for 1 s, shows all four markers and has no hand goes to SAM 3.1 (assemvio/mentor.py's
ViewGate), through the same path as perceive_photo.py: one paid call per prompt, cached, counted in the
shared daily ledger (MAX_API_CALLS in .env). Every checked frame is saved to frames/ and its wire-end
debug image to debug/ (both gitignored) so a wrong verdict can be traced afterwards.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio import config_env, events  # noqa: E402
from assemvio.block import Block  # noqa: E402
from assemvio.colour import colour_observation  # noqa: E402
from assemvio.crosscheck import Look  # noqa: E402
from assemvio.learn import Learner  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.budget import BUDGET_ENV, DailyBudget  # noqa: E402
from assemvio.jobs import Worker  # noqa: E402
from assemvio.mentor import Mentor, ViewGate  # noqa: E402
from assemvio.perf import TIMINGS  # noqa: E402
from assemvio.plan import Plan  # noqa: E402
from assemvio.camera import CAMERA_CONFIG, RigError, load_camera_json, open_camera, set_zoom  # noqa: E402
from assemvio.vision.mentor_view import DEFAULT_PLAN, log, run  # noqa: E402
from assemvio.vision.photo import SEG_PX_PER_MM, answer_crop, draw_terminal_debug, perceive  # noqa: E402
from assemvio.stability import wire_ends  # noqa: E402
from assemvio.zoomfix import ZoomRecovery  # noqa: E402
from assemvio.vision.rig import DEBUG_DIR, DEFAULT_CONFIG, PHOTO_DIR  # noqa: E402


def parser():
    ap = argparse.ArgumentParser(prog="mentor_demo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--cam", type=int, help="camera index (default: camera.json's)")
    ap.add_argument("--prompts", nargs="+", default=["wire"], help="SAM prompts, one paid call each per check")
    ap.add_argument("--voice", action="store_true",
                    help="listen too: spoken check / repeat / confirm / learn / questions press the same keys "
                         "(each realtime session is one paid call; off by default)")
    ap.add_argument("--voice-loose", action="store_true",
                    help="with --voice, the old grammar: repeat / confirm / spoken questions too, and a "
                         "command may be a whole sentence form (default: strict, see voice/intents.parse_strict)")
    return ap


def voice_parser(args):
    """The transcript grammar the Listener uses: strict unless --voice-loose."""
    from assemvio.voice import intents
    return intents.parse if args.voice_loose else intents.parse_strict


def main(argv=None):
    argv = sys.argv if argv is None else argv   # bare call from the assemvio-mentor console script
    args = parser().parse_args(argv[1:])
    args.voice = args.voice or args.voice_loose   # --voice-loose alone still listens
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    config_env.load()   # the same budget SamClient reads; shown in the window
    budget = DailyBudget(int(os.environ.get(BUDGET_ENV, 0) or 0))
    status = lambda: f"SAM calls today {budget.used}/{budget.max_calls}"
    board, block = Board.load(args.config), Block.load()
    plan = Plan.load(args.plan, board)
    cam = args.cam if args.cam is not None else load_camera_json(CAMERA_CONFIG).get("camera", 0)
    from assemvio.tts_piper import speak   # Piper if voices/ has a model, else the pyttsx3 voice
    from assemvio.voice.cue import prewarm, tick
    prewarm()   # opens the audio device now, not on the first tick

    def look_at(frame, prompts, stem):
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(PHOTO_DIR / f"{stem}.png"), frame)
        info = {}
        obs, rows, norm, _, pose = perceive(frame, board, prompts, block=block, info=info)
        log.info("  %s", pose)
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DEBUG_DIR / f"{stem}_ends.png"),
                    draw_terminal_debug(norm, pose, block, rows, SEG_PX_PER_MM))
        for r in rows:
            log.info("  %s (score %.2f): terminal %s, %s mm in front", r["part"], r["score"], r["zone"] or "none",
                     "n/a" if r["dist_mm"] is None else f"{r['dist_mm']:.1f}")
        colour, colour_rows = colour_observation(norm, pose, block, SEG_PX_PER_MM,   # same frame, no API call
                                                 gains=info.get("gains"))   # abstains in dim light
        for r in colour_rows:
            log.info("  colour: %s -> terminal %s, %.1f mm in front, %.0f mm2", r["part"], r["terminal"] or "none",
                     r["dist_mm"], r["area_mm2"])
        log.info("  saved frames/%s.png and debug/%s_ends.png; %s", stem, stem, status())
        return Look(obs, colour, answer_crop(norm, pose, block, SEG_PX_PER_MM),
                    ends=wire_ends(rows, colour_rows))   # the vote's scene guard compares them

    check = lambda frame: look_at(frame, args.prompts, f"mentor_{time.strftime('%Y%m%d-%H%M%S')}_step{mentor.step.id}")
    learn_look = lambda frame, prompts: look_at(frame, prompts, f"learn_{time.strftime('%Y%m%d-%H%M%S')}")

    try:
        cap = open_camera(cam)
    except RigError as e:
        print(f"FAIL: {e}")
        return 1
    jobs = Worker()   # SAM, Spark and learn run here; the window never waits on them (P4)
    speech = Worker(name="assemvio-speech")   # words never wait behind a SAM call (P4b-2)
    mentor = Mentor(plan, perceive=check, speak=speak, cue=tick, jobs=jobs, speech=speech)
    # learn mode's words go on screen big and into the speech queue, as the mentor's do
    learner = Learner(board, look=learn_look, speak=mentor._out)
    listener = ears = voice = None
    if args.voice:   # the Listener mutes its own mic frames while speak() talks (voice/mic_state)
        from assemvio.voice.bridge import VoiceBridge
        from assemvio.voice.listener import Listener
        ears = Worker(name="assemvio-voice")   # its own lane: a spoken "repeat" never waits behind SAM
        voice = VoiceBridge(ears)
        listener = Listener(voice.on_intent, parse=voice_parser(args), private_none=not args.voice_loose).start()
    log.info("event log: %s", events.start_session(ROOT / "logs").path)   # logs/<session>.jsonl, gitignored
    print(f"{status()}. n = step done, check it; r = repeat; ? = ask (type, Enter); L = learn; q = quit.")
    mentor.start()
    try:
        zoom_saved = load_camera_json(CAMERA_CONFIG).get("props", {}).get("zoom")
        recovery = None   # re-apply camera.json's zoom when the gate trips (at most once per 5 s)
        if zoom_saved is not None:
            recovery = ZoomRecovery(lambda: set_zoom(cap, zoom_saved), mentor._out)
        return run(cap, ViewGate(board, block), mentor, show=lambda img: cv2.imshow("Assemvio mentor", img),
                   key=lambda: cv2.waitKey(1) & 0xFF, status=status, learner=learner, jobs=jobs, voice=voice,
                   zoom=recovery, scrub_ignored=not args.voice_loose)
    finally:
        if listener is not None:
            listener.stop()
            ears.stop()
        jobs.stop()
        speech.stop()
        log.info("timings (ms):\n%s", TIMINGS.table())
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
