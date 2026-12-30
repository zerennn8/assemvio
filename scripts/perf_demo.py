"""Timing run of the mentor demo's frame loop on a replayed photo, with fakes for every slow call.

    python scripts/perf_demo.py [--seconds 60] [--look-s 0.5] [--photo test_photos/oct29_144847.png]

Real: ViewGate (markers, block, hand check) and render() on a 1920x1080 photo, Mentor, Learner (LF-2's
camera-only fallback, since the fake compiler always fails). Fake: the camera (the photo at 30 fps), the shape check
(sleeps --look-s, then sees exactly what the step expects), the model (sleeps --answer-s), speak (sleeps 50 ms per
character, mic muted meanwhile), the window (no imshow: headless). No model, no .env.
Keys are scripted on the clock: n every 5 s, a typed "?why" every 20 s, L at 35 s and its narration at 40 s.
Prints p50/p95 per item (assemvio/perf.py) as a markdown table for docs/PERF.md.
"""
import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio.board import Board  # noqa: E402
from assemvio.crosscheck import Look  # noqa: E402
from assemvio.jobs import Worker  # noqa: E402
from assemvio.learn import Learner  # noqa: E402
from assemvio.mentor import Mentor, ViewGate  # noqa: E402
from assemvio.observe import Observation, Seen  # noqa: E402
from assemvio.perf import TIMINGS  # noqa: E402
from assemvio.plan import Plan  # noqa: E402
from assemvio.vision.mentor_view import DEFAULT_PLAN, run  # noqa: E402
from assemvio.vision.rig import DEFAULT_CONFIG  # noqa: E402
from assemvio.voice import mic_state  # noqa: E402

FPS = 30
SPEAK_S_PER_CHAR = 0.05


class ReplayCap:
    """The same photo at FPS until `seconds` have passed. read() waits for the next frame time, as a camera does."""

    def __init__(self, frame, seconds, clock=time.monotonic):
        self.frame, self.clock = frame, clock
        self.t0 = self.next = clock()
        self.end = self.t0 + seconds

    def read(self):
        now = self.clock()
        if now >= self.end:
            return False, None
        if now < self.next:
            time.sleep(self.next - now)
        self.next = max(self.next + 1 / FPS, self.clock())
        return True, self.frame


def fake_speak(text):
    mic_state.start_speaking()
    try:
        time.sleep(SPEAK_S_PER_CHAR * len(text))
    finally:
        mic_state.stop_speaking()


def script(t0, schedule, clock=time.monotonic):
    """key(): the next scripted key once its time (s after t0) has come, else -1 (no key this frame)."""
    todo = sorted(schedule)

    def key():
        if todo and clock() - t0 >= todo[0][0]:
            return todo.pop(0)[1]
        return -1
    return key


def schedule_for(seconds):
    keys = [(t, ord("n")) for t in range(2, int(seconds), 5)]
    for t in range(10, int(seconds), 20):
        keys += [(t + i * 0.01, ord(c)) for i, c in enumerate("?why")] + [(t + 0.05, 13)]
    if seconds > 41:   # after the 30 s question; the narration is typed once the look has landed
        keys += [(35.0, ord("L"))] + [(40.0 + i * 0.01, ord(c)) for i, c in enumerate("red in 2")] + [(40.1, 13)]
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--look-s", type=float, default=0.5, help="fake shape check time (default 0.5 s)")
    ap.add_argument("--answer-s", type=float, default=0.8, help="fake answer time (default 0.8 s)")
    ap.add_argument("--async", dest="use_jobs", action="store_true",
                    help="the shape check, the model and learn on the perception lane, speech on its own (assemvio/jobs.py)")
    ap.add_argument("--photo", default=str(ROOT / "test_photos" / "oct29_144847.png"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    board = Board.load(DEFAULT_CONFIG)
    plan = Plan.load(DEFAULT_PLAN, board)
    frame = cv2.imread(args.photo)
    if frame is None:
        print(f"FAIL: can't read {args.photo}")
        return 1

    def expected_look(mentor):
        parts = {s: Seen(p.part, 0.0) for s, p in plan.expected_after(mentor.k).items()}
        return Look(Observation(dict(parts), set()), Observation(dict(parts), set()))

    def perceive(_frame):
        time.sleep(args.look_s)
        return expected_look(mentor)

    def answer(question, context, crop=None):
        time.sleep(args.answer_s)
        return "The red wire goes into terminal 2."

    def learn_look(_frame):
        time.sleep(args.look_s)
        return expected_look(mentor)

    def no_compiler(messages, **kw):
        raise RuntimeError("fake compiler: always down")   # LF-2: learn falls back to camera-only

    jobs = Worker() if args.use_jobs else None   # the worker times each job under its kind
    speech = Worker(name="assemvio-speech") if args.use_jobs else None   # P4b-2: speech on its own lane
    wrap = (lambda name, fn: fn) if jobs else TIMINGS.wrap
    mentor = Mentor(plan, perceive=wrap("shape", perceive), speak=wrap("speak", fake_speak),
                    answer=wrap("answer", answer), jobs=jobs, speech=speech)
    mentor.ask = TIMINGS.wrap("answer_submit", mentor.ask)   # with the worker: only the submit

    learned = Path(tempfile.mkdtemp()) / "plan_learned.json"
    learner = Learner(board, look=wrap("learn_look", learn_look), speak=mentor._out, ask=no_compiler, path=learned)
    if not jobs:
        learner.finish = TIMINGS.wrap("learn_finish", learner.finish)

    cap = ReplayCap(frame, args.seconds)
    scripted = script(cap.t0, schedule_for(args.seconds))

    def key():
        if mentor.done:   # the plan has 2 steps: start over, so every n has a step to check
            mentor.done = False
            mentor.start()
        return scripted()

    mentor.start()
    run(cap, ViewGate(board), mentor, show=lambda img: None, key=key, status=lambda: "perf", learner=learner,
        jobs=jobs)
    if jobs:
        jobs.stop()
        speech.stop()
    print(TIMINGS.table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
