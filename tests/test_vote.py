"""The vote: when SAM and colour disagree on a terminal, 3 fresh frames each get the full check and each
terminal goes by majority. Fakes only: no camera, no SAM, no Spark."""
import tempfile
import unittest
from pathlib import Path

from assemvio import events
from assemvio.budget import BudgetExceeded
from assemvio.crosscheck import CrossCheckVerifier
from assemvio.events import read_events
from assemvio.mentor import Mentor, View
from tests.test_mentor import BOARD, PLAN, READY, FakePerceive, Clock, look, split

NOT_READY = View(False, "hand in view")
DISAGREE_T2 = split({"T2": "red wire"}, {})          # SAM sees the red wire, colour sees nothing
PASS_ = look(T2="red wire")
FAIL_ = look(T2="blue wire")
UNSURE_ = split({"T2": "red wire"}, {"T2": "blue wire"})


class VoteTests(unittest.TestCase):
    def make(self, *results, **kw):
        self.clock, self.events, self.stamps = Clock(), [], []
        inner = FakePerceive(self.events, *results)
        def perceive(frame):
            self.stamps.append(self.clock.t)
            return inner(frame)
        self.perceive = inner
        m = Mentor(PLAN, perceive=perceive, speak=self.events.append, clock=self.clock, **kw)
        m.start()
        return m

    def frames(self, m, n=60, view=READY, dt=0.1):
        for _ in range(n):
            self.clock.t += dt
            m.frame("frame", view)

    def press_n(self, m, **kw):
        m.key("n")
        self.frames(m, **kw)

    def said(self):
        return [e for e in self.events if e not in ("SAM", "TICK")]

    def test_two_of_three_pass_is_a_pass(self):
        m = self.make(DISAGREE_T2, PASS_, UNSURE_, PASS_)
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 4)   # the first look and exactly three fresh ones
        self.assertEqual(self.said()[-2:], ["Step 1 done.", "Blue wire into terminal 3."])
        self.assertEqual(m.k, 1)

    def test_pass_fail_unsure_is_unsure(self):
        m = self.make(DISAGREE_T2, PASS_, FAIL_, UNSURE_)
        self.press_n(m)
        self.assertEqual(m.last.state, "UNSURE")
        self.assertEqual(m.k, 0)
        self.assertEqual(self.said()[-1], "Not sure about terminal 2. Check it.")

    def test_three_fails_is_a_fail(self):
        m = self.make(DISAGREE_T2, FAIL_, FAIL_, FAIL_)
        self.press_n(m)
        self.assertEqual(m.last.state, "FAIL")
        self.assertEqual(self.said()[-1], "Terminal 2 needs the red wire.")

    def test_the_budget_refusing_mid_vote_is_unsure(self):
        m = self.make(DISAGREE_T2, PASS_, BudgetExceeded("SAM calls used up"))
        self.press_n(m)
        self.assertEqual(m.last.state, "UNSURE")
        self.assertEqual(m.k, 0)
        self.assertEqual(self.perceive.calls, 3)
        self.assertIn("T2", m.last.reason)

    def test_a_gate_that_never_clears_is_unsure_after_5_seconds(self):
        m = self.make(DISAGREE_T2, PASS_, PASS_, PASS_)
        m.key("n")
        self.frames(m, 1)                           # the first look, on a clear view
        t0 = self.clock.t
        self.frames(m, 100, view=NOT_READY)
        self.assertEqual(self.perceive.calls, 1)
        self.assertEqual(m.last.state, "UNSURE")
        self.assertIn("view", m.last.reason)
        self.assertEqual(m.k, 0)

    def test_the_gate_clearing_late_still_votes(self):
        m = self.make(DISAGREE_T2, PASS_, PASS_, PASS_)
        m.key("n")
        self.frames(m, 1)
        self.frames(m, 30, view=NOT_READY)          # 3 s of hand in view: inside the 5 s
        self.frames(m, 40)
        self.assertEqual(m.k, 1)

    def test_frames_are_at_least_300_ms_apart(self):
        m = self.make(DISAGREE_T2, PASS_, PASS_, PASS_)
        self.press_n(m, dt=0.05)
        gaps = [b - a for a, b in zip(self.stamps, self.stamps[1:])]
        self.assertEqual(len(self.stamps), 4)
        self.assertTrue(all(g >= 0.3 - 1e-9 for g in gaps), gaps)

    def test_colour_alone_or_sam_alone_never_passes(self):
        for only in (split({"T2": "red wire"}, {}), split({}, {"T2": "red wire"})):
            with self.subTest(only=only):
                m = self.make(only, only, only, only)
                self.press_n(m)
                self.assertEqual(m.last.state, "UNSURE")
                self.assertEqual(m.k, 0)

    def test_checking_again_is_said_and_shown_once(self):
        m = self.make(DISAGREE_T2, PASS_, PASS_, PASS_)
        m.key("n")
        self.frames(m, 1)
        self.assertEqual(m.message, "Checking again…")
        self.frames(m, 40)
        self.assertEqual(self.said().count("Checking again."), 1)

    def test_agreeing_looks_never_vote(self):
        m = self.make(look(T2="red wire"))
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 1)
        self.assertNotIn("Checking again.", self.said())

    def test_a_vote_costs_at_most_three_calls(self):
        m = self.make(DISAGREE_T2)                  # disagrees on every call
        self.press_n(m, n=200)
        self.assertEqual(self.perceive.calls, 4)

    def test_without_a_vote_the_single_recheck_is_as_before(self):
        m = self.make(DISAGREE_T2, DISAGREE_T2, vote=False)
        self.press_n(m)
        self.assertEqual(self.perceive.calls, 2)
        self.assertEqual(m.last.state, "UNSURE")   # the old single recheck, still split


class VoteLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(events.configure, None)

    def test_each_frames_terminals_and_the_tally_are_logged(self):
        target = events.start_session(Path(self.tmp.name) / "logs")
        clock = Clock()
        perceive = FakePerceive([], DISAGREE_T2, PASS_, PASS_, UNSURE_)
        m = Mentor(PLAN, perceive=perceive, speak=lambda t: None, clock=clock)
        m.start()
        m.key("n")
        for _ in range(60):
            clock.t += 0.1
            m.frame("frame", READY)
        votes = [e["payload"] for e in read_events(target.path) if e["kind"] == "vote"]
        self.assertEqual([v["results"] for v in votes[:3]], [{"T2": "PASS"}, {"T2": "PASS"}, {"T2": "UNSURE"}])
        self.assertEqual([v["frame"] for v in votes[:3]], [1, 2, 3])
        self.assertEqual(votes[-1]["tally"], ["T2: PASS 2, UNSURE 1 → PASS"])
        verdicts = [e["payload"]["state"] for e in read_events(target.path) if e["kind"] == "verdict"]
        self.assertEqual(verdicts, ["VERIFYING", "PASS"])   # one verdict for the vote, not one per frame


class SlotResultTests(unittest.TestCase):
    def test_per_terminal_states(self):
        v = CrossCheckVerifier(PLAN, 1)   # step 2: red in T2, blue in T3
        got = v.slot_results(split({"T2": "red wire", "T3": "red wire"}, {"T2": "red wire"}))
        self.assertEqual({s: r[0] for s, r in got.items()}, {"T2": "PASS", "T3": "UNSURE"})
        got = v.slot_results(look(T2="red wire"))
        self.assertEqual({s: r[0] for s, r in got.items()}, {"T2": "PASS", "T3": "INCOMPLETE"})
        got = v.slot_results(look(T2="red wire", T3="red wire"))
        self.assertEqual(got["T3"][0], "FAIL")
        self.assertEqual(got["T3"][1]["kind"], "wrong_part")


FRAMES = Path(__file__).resolve().parent.parent / "frames"
SAVED = {   # frame -> old result (PASS / FAIL / INCOMPLETE never disagreed, so the vote must not touch it)
    "mentor_20261028-235636_step1.png": "PASS", "mentor_20261028-235641_step1.png": "PASS",
    "mentor_20261029-144603_step1.png": "FAIL", "mentor_20261030-120439_step1.png": "FAIL",
    "mentor_20261029-140556_step1.png": "INCOMPLETE",
}


@unittest.skipUnless((FRAMES / next(iter(SAVED))).exists(), "frames/ (gitignored) not on this machine")
class SavedFrameRegressionTests(unittest.TestCase):
    """Saved frames, SAM from cache/sam (budget forced to 0: a miss is refused), colour from the frame. Run
    scripts/vote_regression.py for all of them and the count of disagreements the vote changed."""

    def test_frames_that_never_disagreed_keep_their_verdict(self):
        from unittest import mock
        from scripts import vote_regression as vr
        board, block = vr.Board.load(vr.ROOT / "config" / "board_paper.json"), vr.Block.load()
        plan = vr.Plan.load(vr.ROOT / "config" / "plan_demo.json", board)
        with mock.patch.dict("os.environ", {"MAX_API_CALLS": "0", "ASSEMVIO_SAM_MAX": "0"}):
            for name, old in SAVED.items():
                with self.subTest(name):
                    look_ = vr.read_look(FRAMES / name, board, block)
                    if look_ is None:
                        self.skipTest("no cached SAM answer for this frame")
                    k = int(name.rsplit("step", 1)[1][:-4]) - 1
                    self.assertEqual(vr.run(plan, k, [look_], vote=False)[1], old)
                    self.assertEqual(vr.run(plan, k, [look_], vote=True), (old, old, 0))   # no extra looks


if __name__ == "__main__":
    unittest.main()
