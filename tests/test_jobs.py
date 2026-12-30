"""assemvio/jobs.py: one worker thread + queue for the shape check / the model / TTS / learn, and the mentor on top of it.

No camera, no API: jobs are fakes held on threading.Events, so "the camera loop never blocks" is a timing
fact the test can check (a held job, a frame() that returns at once).
"""
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from assemvio.board import Board
from assemvio.crosscheck import Look
from assemvio.jobs import Worker
from assemvio.mentor import Mentor, View
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
PLAN = Plan.load(ROOT / "config" / "plan_demo.json", BOARD)
READY = View(True, "clear")
FRAME = np.zeros((8, 8, 3), np.uint8)


def look(**slots):
    o = lambda: Observation({s: Seen(p, 90.0) for s, p in slots.items()}, set())
    return Look(o(), o())


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.w = Worker()
        self.addCleanup(self.w.stop)

    def test_a_job_runs_on_the_worker_thread_and_its_result_is_applied_by_poll(self):
        seen = []
        job = self.w.submit("shape", lambda: threading.current_thread().name, step_id=1, frame_id="abc",
                            on_done=lambda j: seen.append((j.result, threading.current_thread().name)))
        self.assertEqual((job.kind, job.step_id, job.frame_id), ("shape", 1, "abc"))
        self.assertIsInstance(job.t_monotonic, float)
        self.assertTrue(self.w.drain(2.0))
        self.assertEqual(seen, [])   # nothing is applied until the main thread polls
        self.w.poll(current_step=1)
        self.assertEqual(seen, [("assemvio-worker", threading.current_thread().name)])

    def test_submit_never_waits_for_a_running_job(self):
        hold = threading.Event()
        self.w.submit("shape", hold.wait)
        t0 = time.perf_counter()
        for _ in range(5):
            self.w.submit("answer", lambda: None)
        self.assertLess(time.perf_counter() - t0, 0.05)
        self.assertTrue(self.w.busy())
        hold.set()
        self.assertTrue(self.w.drain(2.0))
        self.assertFalse(self.w.busy())

    def test_job_ids_increase_and_jobs_run_in_order(self):
        order = []
        jobs = [self.w.submit("learn", lambda i=i: order.append(i)) for i in range(3)]
        self.assertTrue(self.w.drain(2.0))
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual([j.job_id for j in jobs], sorted(j.job_id for j in jobs))

    def test_learn_look_and_learn_compile_do_not_make_each_other_stale(self):
        got = []
        self.w.submit("learn_look", lambda: "look", on_done=lambda j: got.append(j.result))
        self.w.submit("learn_compile", lambda: "compile", on_done=lambda j: got.append(j.result))
        self.w.drain(2.0)
        self.w.poll()
        self.assertEqual(got, ["look", "compile"])   # one shared kind would drop the older, the look

    def test_an_exception_is_handed_to_on_done_not_raised(self):
        got = []
        self.w.submit("shape", lambda: 1 / 0, on_done=lambda j: got.append(type(j.error)))
        self.w.drain(2.0)
        self.w.poll()
        self.assertEqual(got, [ZeroDivisionError])

    def test_each_job_is_timed_under_its_kind(self):
        from assemvio.perf import Timings
        tm = Timings()
        w = Worker(timings=tm)
        self.addCleanup(w.stop)
        w.submit("speak", lambda: time.sleep(0.01))
        w.drain(2.0)
        self.assertGreaterEqual(tm.report()["speak"][1], 9.0)


class AsyncMentorTests(unittest.TestCase):
    def make(self, perceive, answer=lambda q, c, crop=None: "Terminal 2."):
        self.w = Worker()
        self.addCleanup(self.w.stop)
        self.said = []
        m = Mentor(PLAN, perceive=perceive, speak=self.said.append, answer=answer, jobs=self.w)
        m.start()
        return m

    def settle(self, m):
        self.assertTrue(self.w.drain(3.0))
        self.w.poll(current_step=m.step.id)
        self.assertTrue(self.w.drain(3.0))   # the speech that poll queued

    def test_frame_returns_at_once_while_shape_runs_and_the_verdict_lands_on_poll(self):
        hold = threading.Event()
        m = self.make(lambda f: (hold.wait(), look(T2="red wire"))[1])
        m.key("n")
        t0 = time.perf_counter()
        for _ in range(3):
            self.assertIsNone(m.frame(FRAME, READY))   # one job submitted, then frames go on
        self.assertLess(time.perf_counter() - t0, 0.1)
        self.assertEqual(m.k, 0)
        hold.set()
        self.settle(m)
        self.assertEqual(m.k, 1)   # step 1 passed, step 2 begun
        self.assertTrue(self.said[-1].endswith("Blue wire into terminal 3."))   # with "Step 1 done." (P4b-3)

    def test_one_shape_job_per_n_press(self):
        calls = []
        m = self.make(lambda f: (calls.append(1), look())[1])
        m.key("n")
        for _ in range(5):
            m.frame(FRAME, READY)
        self.settle(m)
        self.assertEqual(len(calls), 1)

    def test_the_look_is_stamped_with_the_jobs_step_and_frame(self):
        m = self.make(lambda f: look(T2="red wire"))
        m.key("n")
        m.frame(FRAME, READY)
        self.settle(m)
        self.assertEqual(m.last_look.step_id, 1)
        self.assertEqual(len(m.last_look.frame_id), 12)

    def test_a_failed_check_is_spoken_not_raised(self):
        def boom(f):
            raise RuntimeError("socket")
        m = self.make(boom)
        m.key("n")
        m.frame(FRAME, READY)
        self.settle(m)
        self.assertEqual(self.said[-1], "I couldn't check that. Press n to try again.")

    def test_ask_runs_the_model_off_the_loop_and_speaks_the_answer(self):
        hold = threading.Event()
        m = self.make(lambda f: look(), answer=lambda q, c, crop=None: (hold.wait(), "Terminal 2.")[1])
        t0 = time.perf_counter()
        m.ask("where does red go?")
        self.assertLess(time.perf_counter() - t0, 0.05)
        hold.set()
        self.settle(m)
        self.assertEqual(self.said[-1], "Terminal 2.")

    def test_speech_runs_on_the_worker(self):
        threads = []
        self.w = Worker()
        self.addCleanup(self.w.stop)
        m = Mentor(PLAN, perceive=lambda f: look(), speak=lambda t: threads.append(threading.current_thread().name),
                   jobs=self.w)
        m.start()
        self.assertTrue(self.w.drain(2.0))
        self.assertEqual(threads, ["assemvio-worker"])
        self.assertEqual(m.message, "Red wire into terminal 2.")   # on screen at once


if __name__ == "__main__":
    unittest.main()


class LoopTests(unittest.TestCase):
    """mentor_view.run with a worker: L and Enter hand the learner to the worker; frames keep coming."""

    def test_l_runs_the_look_on_the_worker_and_typing_starts_when_it_lands(self):
        from assemvio.vision.mentor_view import run
        w = Worker()
        self.addCleanup(w.stop)
        hold, calls = threading.Event(), []

        class Learner:
            showing = None

            def start(self, frame, view):
                calls.append(("start", threading.current_thread().name))
                hold.wait(2.0)
                return True

            def finish(self, text):
                calls.append(("finish", text))

            def cancel(self):
                calls.append(("cancel",))

        class Cap:
            n = 0

            def read(self):
                self.n += 1
                if self.n == 5:
                    hold.set()   # the look finishes while frames keep coming
                if self.n in (6, 7, 8):
                    w.drain(2.0)
                return self.n < 40, FRAME

        class Gate:
            def assess(self, frame):
                return READY

        mentor = Mentor(PLAN, perceive=lambda f: look(), speak=lambda t: None, jobs=w)
        mentor.start()
        keys = iter([ord("L")] + [-1] * 9 + [ord(c) for c in "red"] + [13] + [-1] * 5 + [ord("q")])
        frames = []
        code = run(Cap(), Gate(), mentor, show=frames.append, key=lambda: next(keys, -1), status=lambda: "",
                   learner=Learner(), jobs=w)
        w.drain(2.0)
        self.assertEqual(code, 0)
        self.assertEqual(calls[0], ("start", "assemvio-worker"))
        self.assertIn(("finish", "red"), calls)
        self.assertGreater(len(frames), 15)


class ApplyRuleTests(unittest.TestCase):
    """P4-3: a cancelled job's result is discarded; only the newest job per kind is applied, and only if its
    step_id is the current step."""

    def setUp(self):
        self.w = Worker()
        self.addCleanup(self.w.stop)
        self.applied = []

    def sub(self, kind, fn=lambda: None, step_id=None):
        return self.w.submit(kind, fn, step_id=step_id, on_done=lambda j: self.applied.append(j.job_id))

    def finish(self, current_step=None):
        self.assertTrue(self.w.drain(2.0))
        self.w.poll(current_step=current_step)

    def test_a_job_cancelled_before_it_starts_never_runs(self):
        hold, ran = threading.Event(), []
        self.sub("shape", hold.wait)
        job = self.sub("answer", lambda: ran.append(1))
        self.w.cancel(job.job_id)
        self.assertFalse(self.w.busy(("answer",)))
        hold.set()
        self.finish()
        self.assertEqual(ran, [])
        self.assertNotIn(job.job_id, self.applied)
        self.assertTrue(job.polled)

    def test_a_job_cancelled_while_running_has_its_result_discarded(self):
        started, hold = threading.Event(), threading.Event()
        job = self.sub("shape", lambda: (started.set(), hold.wait()))
        started.wait(1.0)
        self.w.cancel(job.job_id)
        hold.set()
        self.finish()
        self.assertEqual(self.applied, [])

    def test_cancel_kinds_cancels_every_queued_or_running_job_of_those_kinds(self):
        hold = threading.Event()
        a, b, c = self.sub("shape", hold.wait), self.sub("answer"), self.sub("speak")
        self.assertEqual(self.w.cancel_kinds(("shape", "answer")), [a.job_id, b.job_id])
        hold.set()
        self.finish()
        self.assertEqual(self.applied, [c.job_id])

    def test_only_the_newest_job_of_a_kind_is_applied(self):
        hold = threading.Event()
        old = self.sub("answer", hold.wait)
        new = self.sub("answer")
        other = self.sub("shape")
        hold.set()
        self.finish()
        self.assertEqual(self.applied, [new.job_id, other.job_id])
        self.assertTrue(old.polled)

    def test_a_result_for_another_step_is_dropped(self):
        self.sub("shape", step_id=1)
        self.finish(current_step=2)
        self.assertEqual(self.applied, [])

    def test_untagged_jobs_apply_on_any_step(self):
        job = self.sub("speak")
        self.finish(current_step=2)
        self.assertEqual(self.applied, [job.job_id])


class CancelTests(unittest.TestCase):
    def test_mentor_cancel_discards_the_shape_job_and_n_checks_again(self):
        w = Worker()
        self.addCleanup(w.stop)
        hold, said = threading.Event(), []
        m = Mentor(PLAN, perceive=lambda f: (hold.wait(), look(T2="red wire"))[1], speak=said.append, jobs=w)
        m.start()
        m.key("n")
        m.frame(FRAME, READY)
        self.assertTrue(m.cancel())
        self.assertFalse(m.cancel())   # nothing left to cancel
        hold.set()
        w.drain(2.0)
        w.poll(current_step=m.step.id)
        self.assertEqual((m.k, m.last), (0, None))   # the result was discarded
        self.assertIn("cancelled", m.status)
        hold.clear()
        hold.set()
        m.key("n")
        m.frame(FRAME, READY)   # a new job: pending was cleared
        w.drain(2.0)
        w.poll(current_step=m.step.id)
        self.assertEqual(m.k, 1)

    def test_a_dropped_shape_job_does_not_leave_the_mentor_waiting(self):
        w = Worker()
        self.addCleanup(w.stop)
        m = Mentor(PLAN, perceive=lambda f: look(), speak=lambda t: None, jobs=w)
        m.start()
        m.key("n")
        m.frame(FRAME, READY)
        w.drain(2.0)
        w.poll(current_step=99)   # as if the step had moved on
        m.key("n")
        calls = []
        m.perceive = lambda f: (calls.append(1), look())[1]
        m.frame(FRAME, READY)
        w.drain(2.0)
        self.assertEqual(calls, [1])

    def test_esc_during_a_job_cancels_it_and_esc_again_quits(self):
        from assemvio.vision.mentor_view import run
        w = Worker()
        self.addCleanup(w.stop)
        hold = threading.Event()
        m = Mentor(PLAN, perceive=lambda f: (hold.wait(2.0), look(T2="red wire"))[1], speak=lambda t: None, jobs=w)
        m.start()

        class Cap:
            n = 0

            def read(self):
                self.n += 1
                if self.n == 6:
                    hold.set()
                    w.drain(2.0)
                return self.n < 50, FRAME

        class Gate:
            def assess(self, frame):
                return READY
        keys = iter([ord("n"), -1, 27, -1, -1, -1, -1, 27, ord("n")])
        frames = []
        code = run(Cap(), Gate(), m, show=frames.append, key=lambda: next(keys, -1), status=lambda: "", jobs=w)
        self.assertEqual(code, 0)
        self.assertEqual(len(frames), 8)   # the first Esc cancelled; the second quit
        self.assertEqual(m.k, 0)   # the cancelled check never counted


class SpeakQueueTests(unittest.TestCase):
    """P4-4: speak() runs on the worker; a new message cancels one that is queued but not started."""

    def setUp(self):
        self.w = Worker()
        self.addCleanup(self.w.stop)

    def test_a_new_message_cancels_a_queued_one_but_not_the_one_being_said(self):
        said, started, hold = [], threading.Event(), threading.Event()

        def speak(text):
            started.set()
            hold.wait(2.0)
            said.append(text)
        a = self.w.submit("speak", lambda: speak("one"), replace_queued=True)
        started.wait(1.0)
        b = self.w.submit("speak", lambda: speak("two"), replace_queued=True)
        c = self.w.submit("speak", lambda: speak("three"), replace_queued=True)
        hold.set()
        self.assertTrue(self.w.drain(2.0))
        self.assertEqual(said, ["one", "three"])
        self.assertEqual((a.cancelled, b.cancelled, c.cancelled), (False, True, False))

    def test_replacing_speech_leaves_other_kinds_queued(self):
        hold, ran = threading.Event(), []
        self.w.submit("shape", hold.wait)
        self.w.submit("answer", lambda: ran.append("answer"))
        self.w.submit("speak", lambda: ran.append("speak"), replace_queued=True)
        hold.set()
        self.w.drain(2.0)
        self.assertEqual(ran, ["answer", "speak"])

    def test_the_mentor_coalesces_its_words_when_the_worker_is_busy(self):
        # P4-4 said only the latest words; P4b-3 (builder, Oct 30): never drop a status line, coalesce.
        hold, said = threading.Event(), []
        self.w.submit("shape", hold.wait)   # the worker is busy: the start message waits in the queue
        m = Mentor(PLAN, perceive=lambda f: look(), speak=said.append, jobs=self.w)
        m.start()
        m.key("r")   # the same instruction again: said once, not twice
        m._out("Terminal 2 is empty: add red wire.")
        hold.set()
        self.w.drain(2.0)
        both = "Red wire into terminal 2. Terminal 2 is empty: add red wire."
        self.assertEqual(said, [both])
        self.assertEqual(m.message, both)

    def test_the_mic_is_zeroed_while_the_worker_speaks(self):
        import tempfile
        from assemvio.tts_piper import PiperSpeak
        from assemvio.voice import mic_state
        model = Path(tempfile.mkdtemp()) / "voice.onnx"
        model.write_bytes(b"")
        muted = []

        class Voice:
            def synthesize(self, text):
                return [text]
        speak = PiperSpeak(model, load=lambda p: Voice(),
                           play=lambda chunks, first: (first(), muted.append(mic_state.mic_muted())))
        self.w.submit("speak", lambda: speak("Red wire into terminal 2."), replace_queued=True)
        self.w.drain(2.0)
        self.assertEqual(muted, [True])


class LearnTypingTests(unittest.TestCase):
    """P4b-1: L switches to narration the instant it is pressed; while the look is pending, every key but
    Esc is narration text, never a command."""

    def drive(self, keys, look_ok=True, release_at=None, drain_at=None):
        from assemvio.vision.mentor_view import run
        w = Worker()
        self.addCleanup(w.stop)
        hold = threading.Event()
        self.addCleanup(hold.set)
        calls, typed = [], []

        class Learner:
            showing = None

            def start(self, frame, view):
                hold.wait(3.0)   # the fake 3 s look
                calls.append("start")
                return look_ok

            def finish(self, text):
                calls.append(("finish", text))

            def cancel(self):
                calls.append("cancel")

        class Cap:
            n = 0

            def read(self):
                self.n += 1
                if self.n == release_at:
                    hold.set()
                    w.drain(4.0)
                if self.n == drain_at:
                    w.drain(4.0)
                return self.n < 60, FRAME

        class Gate:
            def assess(self, frame):
                return READY

        m = Mentor(PLAN, perceive=lambda f: look(), speak=lambda t: None, jobs=w)
        m.start()
        commands = []
        m.key = commands.append
        script = iter(keys)
        t0 = time.perf_counter()
        code = run(Cap(), Gate(), m, show=lambda img: None, key=lambda: next(script, -1), status=lambda: "",
                   on_typing=typed.append, learner=Learner(), jobs=w)
        took, at_return = time.perf_counter() - t0, list(calls)   # before the held look is let go
        hold.set()
        w.drain(4.0)
        return code, commands, typed, at_return, took

    def test_n_r_c_typed_during_a_pending_look_go_to_the_narration(self):
        keys = [ord("L")] + [ord(ch) for ch in "n r c"] + [-1] * 3 + [ord("q")]
        code, commands, typed, calls, took = self.drive(keys)
        self.assertEqual(commands, [])            # no command fired
        self.assertEqual(typed[-1], "n r cq")     # q is text too while narrating
        self.assertNotIn("start", calls)          # all of it happened while the look was still pending
        self.assertLess(took, 2.0)

    def test_enter_after_the_look_lands_hands_the_text_to_finish(self):
        keys = [ord("L")] + [ord(ch) for ch in "red"] + [-1] * 10 + [13, ord("q")]
        code, commands, typed, calls, _ = self.drive(keys, release_at=6, drain_at=len(keys))   # the job Enter started ends before q
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["start", ("finish", "red")])
        self.assertEqual(commands, [])

    def test_an_untrusted_look_ends_the_narration(self):
        keys = [ord("L"), ord("x")] + [-1] * 10 + [ord("n"), ord("q")]
        code, commands, typed, calls, _ = self.drive(keys, look_ok=False, release_at=5)
        self.assertEqual(code, 0)
        self.assertEqual(commands, ["n"])   # after the look said no, keys are commands again

    def test_esc_during_the_pending_look_cancels_it_and_the_narration(self):
        keys = [ord("L"), ord("x"), 27, -1, ord("q")]
        code, commands, typed, calls, _ = self.drive(keys)
        self.assertEqual(code, 0)
        self.assertIn("cancel", calls)
        self.assertNotIn(("finish", "x"), calls)


class SpeechLaneTests(unittest.TestCase):
    """P4b-2: speech has its own worker thread + queue; the shape check, the model and learn stay on the perception lane."""

    def setUp(self):
        self.perception, self.speech = Worker(), Worker(name="assemvio-speech")
        self.addCleanup(self.perception.stop)
        self.addCleanup(self.speech.stop)

    def test_speech_starts_within_100_ms_while_a_3_s_shape_job_runs(self):
        shape_started, hold, spoke = threading.Event(), threading.Event(), {}
        self.addCleanup(hold.set)

        def shape(frame):
            shape_started.set()
            hold.wait(3.0)
            return look(T2="red wire")
        m = Mentor(PLAN, perceive=shape, speak=lambda t: spoke.setdefault(t, (time.perf_counter(),
                                                                         threading.current_thread().name)),
                   jobs=self.perception, speech=self.speech)
        m.start()
        self.speech.drain(2.0)
        spoke.clear()
        m.key("n")
        m.frame(FRAME, READY)
        self.assertTrue(shape_started.wait(1.0))
        self.speech.drain(2.0)   # PL-1: n says "Checking." first
        spoke.clear()
        t0 = time.perf_counter()
        m.key("r")   # repeat the instruction while the shape check is busy
        deadline = time.perf_counter() + 1.0
        while len(spoke) < 1 and time.perf_counter() < deadline:
            time.sleep(0.005)
        when, thread = spoke["Red wire into terminal 2."]
        self.assertEqual(thread, "assemvio-speech")
        self.assertFalse(hold.is_set())   # the shape check still running
        self.assertLess(max(0.0, when - t0) * 1000, 100)

    def test_shape_answer_and_learn_stay_on_the_perception_lane(self):
        names = []
        rec = lambda: names.append(threading.current_thread().name)
        m = Mentor(PLAN, perceive=lambda f: (rec(), look())[1], speak=lambda t: None,
                   answer=lambda q, c, crop=None: (rec(), "ok")[1], jobs=self.perception, speech=self.speech)
        m.start()
        m.key("n")
        m.frame(FRAME, READY)
        m.ask("why?")
        self.perception.drain(2.0)
        self.assertEqual(names, ["assemvio-worker", "assemvio-worker"])

    def test_the_mic_is_zeroed_while_the_speech_lane_speaks(self):
        import tempfile
        from assemvio.tts_piper import PiperSpeak
        from assemvio.voice import mic_state
        model = Path(tempfile.mkdtemp()) / "voice.onnx"
        model.write_bytes(b"")
        muted = []

        class Voice:
            def synthesize(self, text):
                return [text]
        speak = PiperSpeak(model, load=lambda p: Voice(),
                           play=lambda chunks, first: (first(), muted.append(mic_state.mic_muted())))
        m = Mentor(PLAN, perceive=lambda f: look(), speak=speak, jobs=self.perception, speech=self.speech)
        m.start()
        self.speech.drain(2.0)
        self.assertEqual(muted, [True])

    def test_each_job_records_how_long_it_waited_to_start(self):
        from assemvio.perf import Timings
        tm = Timings()
        w = Worker(timings=tm, name="assemvio-speech")
        self.addCleanup(w.stop)
        w.submit("speak", lambda: None)
        w.drain(2.0)
        self.assertEqual(tm.report()["speak_wait"][0], 1)

    def test_jobs_without_on_done_do_not_pile_up_for_poll(self):
        for _ in range(5):
            self.speech.submit("speak", lambda: None)
        self.speech.drain(2.0)
        self.assertEqual(self.speech.poll(), [])


class CoalesceTests(unittest.TestCase):
    """P4b-3: a new message and a queued-not-started one become one utterance; a queued instruction for an
    older step is the only thing replaced."""

    def setUp(self):
        self.speech = Worker(name="assemvio-speech")
        self.addCleanup(self.speech.stop)
        self.hold, self.said = threading.Event(), []
        self.addCleanup(self.hold.set)

    def mentor(self):
        m = Mentor(PLAN, perceive=lambda f: look(T2="red wire"), speak=self.said.append, speech=self.speech,
                   jobs=Worker())
        self.addCleanup(m.jobs.stop)
        return m

    def busy(self):
        """Hold the speech lane with a line being said, so the next ones queue."""
        started = threading.Event()
        self.speech.submit("speak", lambda: (started.set(), self.hold.wait(2.0)))
        started.wait(1.0)

    def finish(self):
        self.hold.set()
        self.assertTrue(self.speech.drain(2.0))

    def test_a_status_line_and_the_next_instruction_become_one_utterance(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        self.busy()
        m._out("Step 1 done.")
        m._out("Now red wire into terminal 2.")
        self.finish()
        self.assertEqual(self.said, ["Step 1 done. Now red wire into terminal 2."])

    def test_a_pass_says_done_and_the_next_step_together(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        self.busy()
        m.key("n")
        m.frame(FRAME, READY)
        m.jobs.drain(2.0)
        m.jobs.poll(current_step=m.step.id)   # PASS: "Step 1 done." then step 2's instruction
        self.finish()
        self.assertEqual(self.said, ["Step 1 done. Blue wire into terminal 3."])

    def test_a_queued_instruction_for_an_older_step_is_replaced(self):
        m = self.mentor()
        self.busy()
        m.start()   # step 1's instruction, queued
        m._begin(1)   # the step moved on before it was said: step 2's instruction
        self.finish()
        self.assertEqual(self.said, ["Blue wire into terminal 3."])

    def test_a_status_line_for_an_older_step_is_kept(self):
        m = self.mentor()
        self.busy()
        m.start()
        m._out("Step 1 done.")
        m._begin(1)
        self.finish()
        self.assertEqual(self.said, ["Step 1 done. Blue wire into terminal 3."])

    def test_a_line_being_said_is_never_merged_into(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        started = threading.Event()
        m.speak = lambda t: (started.set(), self.hold.wait(2.0), self.said.append(t))
        m._out("Step 1 done.")
        started.wait(1.0)
        m._out("Blue wire into terminal 3.")
        self.finish()
        self.assertEqual(self.said, ["Step 1 done.", "Blue wire into terminal 3."])

    def test_lx4_a_line_identical_to_the_one_being_said_is_skipped(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        m.message = ""
        started = threading.Event()
        m.speech.submit("speak", lambda: (started.set(), self.hold.wait(2.0)), data=[("Not sure about terminal 3.", False, 1)])
        started.wait(1.0)
        m._out("Not sure about terminal 3.")
        self.finish()
        self.assertEqual(self.said, [])             # nothing queued behind it
        self.assertEqual(m.message, "")             # the screen is not rewritten either

    def test_lx4_a_different_line_is_still_queued_behind_the_one_being_said(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        m.message = ""
        started = threading.Event()
        m.speech.submit("speak", lambda: (started.set(), self.hold.wait(2.0)), data=[("Step 1 done.", False, 1)])
        started.wait(1.0)
        m._out("Step 2 done.")
        self.finish()
        self.assertEqual(self.said, ["Step 2 done."])

    def test_lx4_the_same_line_is_said_again_once_the_first_is_finished(self):
        m = self.mentor()
        m.start()
        self.speech.drain(2.0)
        self.said.clear()
        m.message = ""
        m._out("Press n.")
        self.speech.drain(2.0)
        m._out("Press n.")
        self.speech.drain(2.0)
        self.assertEqual(self.said, ["Press n.", "Press n."])
