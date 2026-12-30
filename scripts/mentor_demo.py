"""Mentor demo: the voice says each step, n = "done, check it", r = "say that again", ? = type a question
(the local language model answers from the last look; Enter asks, Esc cancels), L = learn, q / Esc quits.

    python scripts/mentor_demo.py [--plan config/plan_demo.json] [--cam N]
    python scripts/mentor_demo.py --plan config/plan_learned.json     (run what L learned, as any plan)
    python scripts/mentor_demo.py --plan "Pump panel A.xlsx"          (a wire list: assemvio/wire_list.py)
    python scripts/mentor_demo.py --plan "Pump panel A.xlsx" --preview  (print its steps or its bad rows, no camera)

The window is the worker's screen (assemvio/vision/worker_view.py); v switches to the setup view and back. Each
unit built gets a folder in records/ with a photo per step and a PDF (assemvio/unit_record.py); u starts the next.
When a check comes back "not sure", o lets a lead settle it with a PIN (assemvio/override.py; scripts/leads.py).

    python scripts/mentor_demo.py --voice        (hands-free: say "check", "repeat", "next unit", "cancel",
                                                  "question, why is it wrong?"; docs/VOICE.md)

With --voice the microphone is on and the keys still work; m switches it off and on. A step the camera can't check
is still confirmed with c: a misheard word must never pass a step.

L (assemvio/learn.py): the expert has built the job; one look (the shape check and the colour
witness), then type what you did and press Enter (one call to the local language model). The
camera decides terminals and colours, the narration the order and a "why" per step. Writes
config/plan_learned.json only if the result validates; never touches plan_demo.json.

Camera index, size, exposure and zoom come from config/camera.json (as check_rig.py --live). On n, the next
frame that is still for 1 s, shows all four markers (three where the connector's config allows it) and has no hand is checked (assemvio/mentor.py's
ViewGate) on this computer, through the same path as perceive_photo.py. Every checked frame is saved to frames/ and its wire-end
debug image to debug/ (both gitignored) so a wrong verdict can be traced afterwards.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio import bayes, config_env, events, hardware, leads, memory, wire_list  # noqa: E402
from assemvio.block import Block  # noqa: E402
from assemvio.colour import colour_observation  # noqa: E402
from assemvio.crosscheck import Look  # noqa: E402
from assemvio.learn import Learner  # noqa: E402
from assemvio.local_llm import warm_in_background  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.jobs import Worker  # noqa: E402
from assemvio.mentor import Mentor, ViewGate, say_instruction  # noqa: E402
from assemvio.override import OverridePanel  # noqa: E402
from assemvio.perf import TIMINGS  # noqa: E402
from assemvio.unit_record import UnitRecords  # noqa: E402
from assemvio.voice.control import VoiceControl, say_check  # noqa: E402
from assemvio.vision import worker_view  # noqa: E402
from assemvio.vision.worker_view import WorkerScreen  # noqa: E402
from assemvio.plan import Plan  # noqa: E402
from assemvio.camera import CAMERA_CONFIG, LiveCamera, RigError, load_camera_json, open_camera, set_zoom  # noqa: E402
from assemvio.vision.mentor_view import DEFAULT_PLAN, log, run  # noqa: E402
from assemvio.vision.photo import SEG_PX_PER_MM, answer_crop, draw_terminal_debug, perceive  # noqa: E402
from assemvio.stability import wire_ends  # noqa: E402
from assemvio.zoomfix import ZoomRecovery  # noqa: E402
from assemvio.vision.rig import DEBUG_DIR, DEFAULT_CONFIG, PHOTO_DIR  # noqa: E402


def parser():
    ap = argparse.ArgumentParser(prog="mentor_demo.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", default=str(DEFAULT_PLAN), help="a plan (.json) or a wire list (.csv, .xlsx)")
    ap.add_argument("--job", help="job name on the screen and in the records (default: the file's name)")
    ap.add_argument("--unit", help="the first unit's serial number (default: the next free number)")
    ap.add_argument("--preview", action="store_true", help="print the plan's steps and stop; no camera")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="board config (default config/board_paper.json)")
    ap.add_argument("--voice", action="store_true", help="listen for spoken commands (docs/VOICE.md)")
    ap.add_argument("--cam", type=int, help="camera index (default: camera.json's)")
    return ap


def load_job(path, board):
    """(job name, Plan) from a plan file or a wire list."""
    if Path(path).suffix.lower() in wire_list.SUFFIXES:
        name, plan = wire_list.load_job(path)
        return name, Plan.from_dict(plan, board)
    return Path(path).stem.replace("_", " "), Plan.load(path, board)


def main(argv=None):
    argv = sys.argv if argv is None else argv   # bare call from the assemvio-mentor console script
    args = parser().parse_args(argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    config_env.load()
    status = lambda: "checks run on this computer"
    board, block = Board.load(args.config), Block.load()
    try:
        job, plan = load_job(args.plan, board)
    except wire_list.WireListError as e:
        print(f"This wire list can't be used yet:\n{e}")
        return 1
    job = args.job or job
    if args.preview:
        print(f"{job}: {len(plan.steps)} steps")
        for s in plan.steps:
            print(f"  {s.id}. {s.instruction}")
        return 0
    wire_model = hardware.wire_model_json()   # None: this connector has no fitted model, both checks as they are
    wire_model = wire_model and bayes.load(wire_model)
    cam = args.cam if args.cam is not None else load_camera_json(CAMERA_CONFIG).get("camera", 0)
    from assemvio.tts_piper import speak   # Piper if voices/ has a model, else the pyttsx3 voice
    from assemvio.voice.cue import prewarm, tick
    if args.voice:
        from assemvio.voice import models
        if models.missing():
            print("Voice input needs its models once: python scripts/get_voice_models.py")
            return 1
    prewarm()   # opens the audio device now, not on the first tick

    def look_at(frame, stem):
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(PHOTO_DIR / f"{stem}.png"), frame)
        info = {}
        obs, rows, norm, pose = perceive(frame, board, block=block, info=info,
                                         min_markers=hardware.MIN_MARKERS)
        log.info("  %s", pose)
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DEBUG_DIR / f"{stem}_ends.png"),
                    draw_terminal_debug(norm, pose, block, rows, SEG_PX_PER_MM))
        for r in rows:
            log.info("  %s (score %.2f): terminal %s, %s mm in front", r["part"], r["score"], r["terminal"] or "none",
                     "n/a" if r["dist_mm"] is None else f"{r['dist_mm']:.1f}")
        colour, colour_rows = colour_observation(norm, pose, block, SEG_PX_PER_MM,   # same frame
                                                 gains=info.get("gains"))   # abstains in dim light
        for r in colour_rows:
            log.info("  colour: %s -> terminal %s, %.1f mm in front, %.0f mm2", r["part"], r["terminal"] or "none",
                     r["dist_mm"], r["area_mm2"])
        obs, colour = bayes.apply(obs, colour, rows, norm, pose, SEG_PX_PER_MM, wire_model, block)
        if wire_model:
            log.info("  wire model: %s", ", ".join(f"{t} {s.part} ({obs.scores.get(t, 1.0):.2f})"
                                                   for t, s in sorted(obs.occupied.items())) or "no wires")
        log.info("  saved frames/%s.png and debug/%s_ends.png", stem, stem)
        return Look(obs, colour, answer_crop(norm, pose, block, SEG_PX_PER_MM),
                    ends=wire_ends(rows, colour_rows),   # the vote's scene guard compares them
                    scene=memory.take(norm, pose, block, SEG_PX_PER_MM))   # to tell later whether a hole changed

    check = lambda frame: look_at(frame, f"mentor_{time.strftime('%Y%m%d-%H%M%S')}_step{mentor.step.id}")
    learn_look = lambda frame: look_at(frame, f"learn_{time.strftime('%Y%m%d-%H%M%S')}")

    try:
        cap = LiveCamera(open_camera(cam), lambda: open_camera(cam))   # reopens it if it drops out
    except RigError as e:
        print(f"FAIL: {e}")
        return 1
    warm_in_background()   # the first model call is slow; checks don't wait for this
    jobs = Worker()   # the shape check, the model and learn run here; the window never waits on them (P4)
    speech = Worker(name="assemvio-speech")   # words never wait behind a shape check (P4b-2)
    records = UnitRecords(ROOT / "records", job, unit=args.unit)   # gitignored
    screen = WorkerScreen(job, unit=lambda: records.unit)

    def observe(kind, **data):
        if kind == "plan" and data["plan"] is not plan:   # L learned a new one: not a unit of this job
            records.job = screen.job = "Learned job"
        screen(kind, **data)   # first: a full disk must not blank the screen
        records(kind, **data)

    voice = None

    def say(step, verdict=None):
        words = say_instruction(step, verdict)   # a fix or "not sure" may say "press n": the hands are busy
        return say_check(words) if verdict is not None and voice is not None and voice.listening else words

    mentor = screen.mentor = Mentor(plan, perceive=check, speak=speak, say=say, cue=tick, jobs=jobs, speech=speech,
                                    observe=observe)

    panel = screen.panel = OverridePanel(mentor, leads.load())

    def next_unit():
        if mentor.done:
            mentor.load_plan(mentor.plan, said="Next unit.")
        else:
            mentor._out("Finish this unit first.")
    if args.voice:
        from assemvio.voice.ears import Ears
        voice = screen.voice = VoiceControl(Ears(models.Recognizer, models.SileroVad), mentor, next_unit)
    # learn mode's words go on screen big and into the speech queue, as the mentor's do
    learner = Learner(board, look=learn_look, speak=mentor._out)
    log.info("event log: %s", events.start_session(ROOT / "logs").path)   # logs/<session>.jsonl, gitignored
    print("n = step done, check it; r = repeat; ? = ask (type, Enter); u = next unit; o = lead; v = setup view; L = learn; "
          "q = quit." + (' Or say: check, repeat, next unit, cancel, question. m = microphone off / on.'
                          if voice else ""))
    cv2.namedWindow("Assemvio mentor", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("Assemvio mentor", worker_view.W, worker_view.H)
    mentor.start()
    if voice is not None:
        voice.ears.start()
    try:
        zoom_saved = load_camera_json(CAMERA_CONFIG).get("props", {}).get("zoom")
        keys = {ord("o"): panel.open, ord("O"): panel.open, ord("u"): next_unit, ord("U"): next_unit,
                ord("v"): screen.toggle, ord("V"): screen.toggle}
        if voice is not None:
            keys.update({ord("m"): voice.toggle, ord("M"): voice.toggle})
        recovery = None   # re-apply camera.json's zoom when the gate trips (at most once per 5 s)
        if zoom_saved is not None:
            recovery = ZoomRecovery(lambda: set_zoom(cap, zoom_saved), mentor._out)
        return run(cap, ViewGate(board, block, min_markers=hardware.MIN_MARKERS), mentor, show=lambda img: cv2.imshow("Assemvio mentor", img),
                   key=lambda: cv2.waitKey(1) & 0xFF, status=status, learner=learner, jobs=jobs,
                   zoom=recovery, screen=screen, voice=voice, panel=panel, keys=keys)
    finally:
        if voice is not None:
            voice.ears.stop()
        jobs.stop()
        speech.stop()
        log.info("timings (ms):\n%s", TIMINGS.table())
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
