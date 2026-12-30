"""The unit record and the worker's screen, both fed by a real Mentor with played-back looks."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from assemvio.mentor import Mentor, View
from assemvio.plan import Plan
from assemvio.unit_record import UNFINISHED, UnitRecords, next_unit, slug
from assemvio.verifier import Verdict
from assemvio.vision.worker_view import H, W, WorkerScreen, unsure_slots
from tests.test_memory import drawn
from tests.test_mentor import look, split

READY, FRAME = View(True, "clear"), np.zeros((90, 160, 3), np.uint8)
STEPS = [{"id": 1, "instruction": "Red wire into terminal 2.", "place": [{"slot": "T2", "part": "red wire"}],
          "verification": "visual"},
         {"id": 2, "instruction": "Blue wire into terminal 3.", "place": [{"slot": "T3", "part": "blue wire"}],
          "verification": "visual"}]
STILL = drawn()
HUMAN = {"id": 3, "instruction": "Tug each wire.", "place": [], "verification": "human"}


class Bench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def start(self, *looks, steps=STEPS, unit=None, **mentor):
        looks = iter(looks)
        self.records = UnitRecords(self.root, "Pump panel A", unit=unit)
        self.now = 0.0
        self.screen = WorkerScreen("Pump panel A", unit=lambda: self.records.unit, clock=lambda: self.now)

        def observe(kind, **data):
            self.screen(kind, **data)
            self.records(kind, **data)

        self.mentor = self.screen.mentor = Mentor(
            Plan.from_dict({"steps": steps}, None), speak=lambda text: None, observe=observe,
            perceive=lambda frame: self.seen(next(looks)), **mentor)
        self.mentor.start()

    def seen(self, look):
        """A played-back look with a picture. Its scene is the same still one unless the test gives another."""
        return replace(look, crop=np.full((40, 60, 3), 200, np.uint8),
                       scene=STILL if look.scene is None else look.scene)

    def check(self):
        self.mentor.key("n")
        self.mentor.frame(FRAME, READY)

    def saved(self, unit="0001"):
        return json.loads((self.root / "Pump-panel-A" / unit / "record.json").read_text(encoding="utf-8"))

    def state(self, view=READY):
        self.assertEqual(self.screen.draw(FRAME, view).shape, (H, W, 3))
        return self.screen.card(view)[0]


class RecordTests(Bench):
    def test_a_unit_with_a_mistake_on_the_way(self):
        self.start(look(T3="red wire"), look(T2="red wire"), look(T2="red wire", T3="blue wire"))
        self.check()
        self.assertEqual(self.saved()["steps"][0]["problems"], ["Wrong: Move red wire from terminal 3 to 2."])
        self.assertEqual(self.saved()["result"], UNFINISHED)
        self.check()
        self.check()
        data = self.saved()
        self.assertEqual((data["result"], data["note"]), ("PASSED", None))
        self.assertEqual([(s["checks"], s["by"], s["photo"]) for s in data["steps"]],
                         [(2, "camera", "step_1.jpg"), (1, "camera", "step_2.jpg")])
        self.assertTrue((self.root / "Pump-panel-A/0001/record.pdf").read_bytes().startswith(b"%PDF"))

    def test_a_step_the_camera_can_t_check_is_recorded_as_the_worker_s(self):
        self.start(look(T2="red wire"), look(T2="red wire", T3="blue wire"), steps=STEPS + [HUMAN])
        self.check()
        self.check()
        self.mentor.key("c")
        last = self.saved()["steps"][2]
        self.assertEqual((last["result"], last["by"], last["photo"]), ("CONFIRMED", "worker", None))

    def test_the_same_unit_left_on_the_bench_is_flagged_not_quietly_passed_twice(self):
        built = look(T2="red wire", T3="blue wire")
        self.start(look(T2="red wire"), built, built)
        self.check()
        self.check()
        self.assertEqual(self.state(), "done")
        self.mentor.load_plan(self.mentor.plan, said="Next unit.")
        self.check()
        self.assertIn("already in place", self.saved("0002")["note"])
        self.assertEqual({w["first"]["photo"] for w in self.saved("0002")["wires"].values()}, {"seen_1.jpg"})
        self.assertEqual(self.state(), "again")

    def test_a_worker_s_step_does_not_hide_a_unit_left_on_the_bench(self):
        built = look(T2="red wire", T3="blue wire")
        self.start(built, steps=STEPS + [HUMAN])
        self.check()
        self.mentor.key("c")
        self.assertIn("already in place", self.saved()["note"])
        self.assertEqual(self.state(), "again")

    def test_the_record_keeps_when_each_wire_was_first_and_last_seen(self):
        t3_split = split({"T2": "red wire", "T3": "blue wire"}, {"T3": "blue wire"})
        self.start(look(T2="red wire"), t3_split, t3_split, vote=False)
        self.check()
        self.check()
        self.mentor.frame(FRAME, READY)
        wire = self.saved()["wires"]["T2"]
        self.assertEqual((wire["part"], wire["now"]), ("red wire", "remembered"))
        self.assertEqual((wire["first"]["step"], wire["last"]["step"], wire["first"]["photo"]), (1, 1, "seen_1.jpg"))
        self.assertTrue((self.root / "Pump-panel-A/0001/seen_1.jpg").is_file())
        self.assertEqual(self.saved()["wires"]["T3"]["now"], "seen")

    def test_a_remembered_wire_never_passes_a_step(self):
        t2_unread = split({"T2": "red wire", "T3": "blue wire"}, {"T3": "blue wire"})
        self.start(look(T2="red wire"), t2_unread, t2_unread, vote=False)
        self.check()
        self.check()
        self.mentor.frame(FRAME, READY)
        self.assertEqual(self.mentor.memory.wires["T2"].now, "remembered")
        self.assertEqual((self.mentor.step.id, self.mentor.last.state), (2, "UNSURE"))
        self.assertIn("right at step 1", self.screen.card(READY)[2])

    def test_a_disturbed_wire_says_so_on_the_not_sure_card(self):
        t2_unread = replace(split({"T2": "red wire", "T3": "blue wire"}, {"T3": "blue wire"}), scene=drawn(T2="blue"))
        self.start(look(T2="red wire"), t2_unread, t2_unread, vote=False)
        self.check()
        self.check()
        self.mentor.frame(FRAME, READY)
        self.assertEqual(self.mentor.memory.wires["T2"].now, "recheck")
        self.assertIn("changed since step 1", self.screen.card(READY)[2])

    def test_a_repeated_serial_never_overwrites_the_first_record(self):
        for _ in range(2):
            self.start(unit="SN/7")
        self.assertEqual(self.saved("SN-7")["attempt"], 1)
        self.assertEqual(self.saved("SN-7_2")["attempt"], 2)

    def test_numbering_and_folder_names(self):
        (self.root / "0009").mkdir()
        (self.root / "SN12").mkdir()
        self.assertEqual(next_unit(self.root), "0010")
        self.assertEqual([slug(s) for s in ("../..", "CON", "a b")], ["unnamed", "CON_", "a-b"])

    def test_a_failing_record_never_stops_the_build(self):
        self.start(look(T2="red wire"))
        self.records.folder = self.root / "gone"
        with self.assertLogs("assemvio.mentor", "ERROR"):
            self.check()
        self.assertEqual(self.mentor.step.id, 2)


class ScreenTests(Bench):
    def test_each_state_has_its_own_card(self):
        self.start(look(), look(T3="red wire"), look(T2="red wire"))
        self.assertEqual(self.state(), "ready")
        self.assertEqual(self.state(View(False, "camera lost, reconnecting")), "lost")
        self.mentor.key("n")
        self.assertEqual(self.state(View(False, "hand in view")), "waiting")
        self.assertIn("hands", self.screen.card(View(False, "hand in view"))[2])
        self.mentor.frame(FRAME, READY)
        self.assertEqual(self.state(), "missing")
        self.check()
        self.assertEqual(self.state(), "wrong")
        self.assertEqual(self.screen.marks("wrong")["T3"], ("wrong", "red"))
        self.check()
        self.assertEqual(self.state(), "pass")
        self.now = 10.0
        self.assertEqual(self.state(), "ready")
        self.assertEqual(self.screen.marks("ready"), {"T2": ("placed", "red"), "T3": ("target", "blue")})

    def test_not_sure_marks_every_terminal_it_names_and_never_looks_like_a_pass(self):
        self.start()
        for reason in ("not sure about: T2, T3 (2 of 3 looks)", "shape and colour disagree: T2, T3", "can't see: T2, T3"):
            self.assertEqual(unsure_slots(reason), ["T2", "T3"])
            self.mentor.last = Verdict("UNSURE", reason=reason)
            self.assertEqual(self.state(), "unsure")
            self.assertEqual(self.screen.marks("unsure"), {"T2": ("unsure", None), "T3": ("unsure", None)})

    def test_a_hole_the_checks_split_on_is_marked_beside_a_sure_mistake(self):
        self.start(split({"T2": "red wire", "T5": "blue wire"}, {"T5": "blue wire"}))
        self.mentor.last_look = split({"T2": "red wire", "T5": "blue wire"}, {"T5": "blue wire"})
        self.mentor.last = Verdict("FAIL", errors=[{"slot": "T5", "kind": "unexpected", "expected": None,
                                                    "observed": "blue wire"}])
        self.assertEqual(self.screen.marks("wrong"), {"T2": ("unsure", None), "T5": ("wrong", "blue")})

    def test_long_words_still_draw(self):
        self.start()
        self.screen.job = "x" * 200
        self.mentor.step.instruction = "word " * 100
        self.screen.draw(FRAME, READY, typing="why " * 60)


if __name__ == "__main__":
    unittest.main()
