"""A lead settles a "not sure": the PIN panel, what an approval may and may not settle, and how the record shows it."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import scripts.leads as leads_cli
from assemvio import events, leads
from assemvio.crosscheck import SCENE_CHANGED, UNSURE_PREFIX
from assemvio.mentor import View
from assemvio.override import ENTER, ESC, IDLE_S, LOCK_S, MAX_WRONG, OverridePanel
from assemvio.unit_record import PASSED_BY_LEAD
from assemvio.verifier import Verdict
from tests.test_memory import drawn
from tests.test_mentor import look, split
from tests.test_pilot_pack import FRAME, Bench

RED2, BOTH = look(T2="red wire"), look(T2="red wire", T3="blue wire")
SPLIT2 = split({"T2": "red wire"}, {})                       # shape sees a wire in T2, colour sees nothing
SPLIT2_BLUE3 = split({"T2": "red wire", "T3": "blue wire"}, {"T3": "blue wire"})


class LeadsFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "leads.json"

    def test_a_pin_names_its_lead_and_is_never_stored(self):
        leads.add("Maria", "4821", self.path)
        leads.add("José", "77310", self.path)
        people = leads.load(self.path)
        self.assertEqual([leads.who(p, people) for p in ("4821", "77310", "0000", "")], ["Maria", "José", None, None])
        self.assertNotIn("4821", self.path.read_text(encoding="utf-8"))

    def test_bad_entries_are_refused(self):
        leads.add("Maria", "4821", self.path)
        for name, pin in (("maria ", "1111"), ("Ana", "4821"), ("Ana", "123"), ("Ana", "12a4"), (" ", "1111"),
                          ("Ana", "١٢٣٤")):
            with self.assertRaises(leads.LeadError):
                leads.add(name, pin, self.path)
        leads.remove("MARIA", self.path)
        self.assertEqual(leads.load(self.path), [])
        with self.assertRaises(leads.LeadError):
            leads.remove("Maria", self.path)

    def test_the_command_line(self):
        with mock.patch.object(leads, "LEADS_JSON", self.path), mock.patch("builtins.print"):
            with mock.patch.object(leads_cli, "getpass", side_effect=["4821", "4812", "4821", "4821"]):
                self.assertEqual(leads_cli.main(["add", "Maria"]), 1)   # typed two different PINs
                self.assertEqual(leads_cli.main(["add", "Maria"]), 0)
            self.assertEqual([leads_cli.main(a) for a in (["list"], ["remove", "Maria"], [])], [0, 0, 2])


class Settling(Bench):
    """A bench whose first check comes back not sure. Without a vote a disagreement gets one more look, so each check
    that ends not sure takes two."""
    def check(self):
        super().check()
        self.settle()

    def settle(self):
        while self.mentor.wanted:
            self.mentor.frame(FRAME, View(True, "clear"))

    def approve(self, lead="Maria"):
        """The lead says it is right, and the fresh look that follows is taken."""
        said = self.mentor.approve(lead, self.mentor.last)
        self.settle()
        return said

    def unsure(self, *looks):
        self.start(*looks, vote=False)
        self.check()
        self.assertTrue(self.mentor.unsure())


class ApproveTests(Settling):
    def test_right_passes_the_step_as_the_lead_s_not_the_camera_s(self):
        logged = []
        with mock.patch("assemvio.mentor.log_event", lambda kind, step, **p: logged.append((kind, p))):
            self.unsure(*[SPLIT2] * 3)
            self.assertEqual(list(self.mentor.unsure()), ["T2"])
            self.assertTrue(self.approve())
        self.assertEqual(self.mentor.step.id, 2)
        self.assertNotIn("PASS", [p.get("state") for kind, p in logged if kind == "verdict"])
        self.assertEqual([p["right"] for kind, p in logged if kind == "override"], [True])
        self.assertNotIn("Maria", str(logged))
        self.assertIn("override", events.KINDS)
        row = self.saved()["steps"][0]
        self.assertEqual((row["result"], row["by"], row["lead_terminals"]), ("APPROVED", "lead", {"T2": "Maria"}))
        self.assertEqual(self.state(), "approved")
        self.assertEqual(self.screen.marks("ready")["T2"], ("led", "red"))

    def test_the_approval_holds_for_later_steps_and_marks_the_unit(self):
        self.unsure(*[SPLIT2] * 3, SPLIT2_BLUE3)
        self.approve()
        self.check()
        self.assertTrue(self.mentor.done)
        data = self.saved()
        self.assertEqual(data["result"], PASSED_BY_LEAD)
        self.assertEqual((data["steps"][1]["result"], data["steps"][1]["lead_terminals"]), ("PASSED", {"T2": "Maria"}))
        self.assertEqual([(d["lead"], d["decision"], d["terminals"], d["photo"]) for d in data["decisions"]],
                         [("Maria", "right", {"T2": "red wire"}, "lead_1.jpg")])
        self.assertTrue((self.root / "Pump-panel-A/0001/lead_1.jpg").is_file())
        self.assertEqual(self.state(), "led")

    def test_a_mistake_elsewhere_in_the_same_look_is_still_a_mistake(self):
        seen = look(T2="red wire", T7="blue wire")   # a weak read of T2 hides the blue wire in the wrong hole
        self.unsure(*[replace(seen, shape=replace(seen.shape, scores={"T2": 0.0}))] * 2)
        self.assertEqual(self.mentor.unsure().keys(), {"T2"})
        self.approve()
        self.assertEqual(self.mentor.last.state, "FAIL")
        self.assertEqual([e["slot"] for e in self.mentor.last.errors], ["T7"])
        self.assertEqual((self.mentor.step.id, self.state()), (1, "wrong"))

    def test_an_approval_works_after_a_vote_too_and_holds_through_the_next_one(self):
        now = [0.0]
        self.start(*[SPLIT2] * 5, SPLIT2_BLUE3, clock=lambda: now[0])
        self.mentor.key("n")
        for _ in range(8):
            now[0] += 1.0
            self.mentor.frame(FRAME, View(True, "clear"))
        self.assertIsNone(self.mentor.voting)
        self.assertTrue(self.approve())
        self.mentor.key("n")
        for _ in range(8):
            now[0] += 1.0
            self.mentor.frame(FRAME, View(True, "clear"))
        self.assertTrue(self.mentor.done)

    def test_something_moving_during_the_check_needs_a_fresh_check(self):
        self.unsure(*[SPLIT2] * 2)
        self.mentor.last = Verdict("UNSURE", reason=f"{UNSURE_PREFIX} T2 ({SCENE_CHANGED})")
        self.assertEqual(self.mentor.unsure(), {})

    def test_a_hole_that_should_be_empty_is_asked_about_as_empty(self):
        self.unsure(*[split({"T2": "red wire", "T7": "blue wire"}, {"T2": "red wire"})] * 3)
        self.assertEqual(self.mentor.unsure(), {"T7": None})
        self.approve()
        self.assertEqual(self.saved()["decisions"][0]["terminals"], {"T7": "empty"})
        self.assertEqual(self.mentor.step.id, 2)

    def test_an_approval_ends_when_the_wire_changes(self):
        for name, later in (("gone", look(T3="blue wire")), ("another wire", look(T2="blue wire", T3="blue wire")),
                            ("one check names a new part", split({"T2": "blue wire", "T3": "blue wire"},
                                                                 {"T3": "blue wire"}))):
            with self.subTest(name):
                self.unsure(*[SPLIT2] * 3, *[later] * 2)
                self.approve()
                self.check()
                self.assertFalse(self.mentor.done)
                self.assertEqual(self.mentor.approved, {})

    def test_an_approval_does_not_outlive_the_unit_or_a_camera_gap(self):
        for end in (lambda m: m.load_plan(m.plan, said="Next unit."), lambda m: m.camera_lost(), lambda m: m.start()):
            self.unsure(*[SPLIT2] * 3)
            self.approve()
            self.assertTrue(self.mentor.approved)
            end(self.mentor)
            self.assertEqual(self.mentor.approved, {})

    def ended(self):
        return self.saved()["decisions"][0]["ended"][0]

    def test_a_swap_the_camera_can_t_read_ends_the_approval(self):
        before, after = drawn(T2="red"), drawn(T2="blue")
        swapped = replace(SPLIT2_BLUE3, scene=after)   # both checks still say exactly what they said before
        self.unsure(*[replace(SPLIT2, scene=before)] * 3, *[swapped] * 2)
        self.approve()
        self.check()
        self.assertEqual((self.mentor.step.id, self.mentor.last.state), (2, "UNSURE"))
        self.assertEqual((self.mentor.approved, list(self.mentor.unsure())), ({}, ["T2"]))
        decision = self.saved()["decisions"][0]
        self.assertEqual((decision["lead"], decision["decision"]), ("Maria", "right"))   # what they said stays
        self.assertEqual(self.ended()["why"], "terminal 2 looks different")
        self.assertEqual(self.ended()["terminal"], "T2")

    def test_no_picture_of_the_hole_ends_the_approval(self):
        with mock.patch.object(Bench, "seen", lambda bench, look: look):
            self.unsure(*[SPLIT2] * 4)
            self.approve()
        self.assertEqual((self.mentor.step.id, self.mentor.approved), (1, {}))

    def test_something_changed_between_the_check_and_the_lead_s_yes(self):
        self.unsure(*[SPLIT2] * 2, *[replace(SPLIT2, scene=drawn(T2="blue"))] * 2)
        self.approve()
        self.assertEqual((self.mentor.step.id, self.mentor.last.state, self.mentor.approved), (1, "UNSURE", {}))

    def test_the_rest_of_the_board_is_judged_on_a_look_taken_after_the_yes(self):
        moved = split({"T2": "red wire", "T7": "blue wire"}, {"T7": "blue wire"})
        self.unsure(*[SPLIT2] * 2, moved)
        self.approve()
        self.assertEqual((self.mentor.step.id, self.mentor.last.state), (1, "FAIL"))

    def test_an_approved_wire_that_comes_loose_needs_a_new_look(self):
        loose = self.doubted(SPLIT2_BLUE3, loose={"T2"})
        self.unsure(*[SPLIT2] * 3, *[loose] * 2)
        self.approve()
        self.check()
        self.assertEqual((self.mentor.step.id, self.ended()["why"]), (2, "terminal 2 is not pushed in"))

    def test_an_approved_wire_the_camera_no_longer_knows_needs_a_new_look(self):
        self.unsure(*[SPLIT2] * 3, *[self.doubted(SPLIT2_BLUE3, unknown={"T2"})] * 2)
        self.approve()
        self.check()
        self.assertEqual((self.mentor.step.id, self.ended()["why"]), (2, "terminal 2 holds a wire the camera doesn't know"))

    def test_a_doubt_the_lead_already_settled_doesn_t_end_the_approval(self):
        self.unsure(*[self.doubted(SPLIT2, loose={"T2"})] * 2, self.doubted(SPLIT2_BLUE3, loose={"T2"}))
        self.approve()
        self.check()
        self.assertTrue(self.mentor.done)

    @staticmethod
    def doubted(look, **doubts):
        """look with Observation.loose or .unknown, which arrive with the branch that checks for them."""
        shape = replace(look.shape, scores={"T2": 0.0})
        vars(shape).update(doubts)
        return replace(look, shape=shape)

    def test_a_vote_that_rested_on_the_lead_in_any_look_says_so(self):
        now, t3_split = [0.0], split({"T2": "red wire", "T3": "blue wire"}, {})
        self.start(*[SPLIT2] * 5, t3_split, *[SPLIT2_BLUE3] * 2, BOTH, clock=lambda: now[0])

        def look_until_done():
            for _ in range(10):
                now[0] += 1.0
                self.mentor.frame(FRAME, View(True, "clear"))
        self.mentor.key("n")
        look_until_done()
        self.assertTrue(self.mentor.approve("Maria", self.mentor.last))
        look_until_done()
        self.mentor.key("n")
        look_until_done()
        self.assertTrue(self.mentor.done)
        self.assertEqual(self.saved()["steps"][1]["lead_terminals"], {"T2": "Maria"})

    def test_a_vote_can_t_lean_on_an_approval_that_ended_during_it(self):
        now, t3_split = [0.0], split({"T2": "red wire", "T3": "blue wire"}, {})
        swapped = replace(SPLIT2_BLUE3, scene=drawn(T2="blue"))
        self.start(*[SPLIT2] * 5, t3_split, SPLIT2_BLUE3, SPLIT2_BLUE3, swapped, clock=lambda: now[0])
        for step in range(3):
            self.mentor.approve("Maria", self.mentor.last) if step == 1 else self.mentor.key("n")
            for _ in range(10):
                now[0] += 1.0
                self.mentor.frame(FRAME, View(True, "clear"))
        self.assertEqual((self.mentor.step.id, self.mentor.last.state, self.mentor.approved), (2, "UNSURE", {}))

    def test_an_approved_wire_is_never_remembered_as_seen(self):
        self.unsure(*[SPLIT2] * 3)
        self.approve()
        wire = self.saved()["wires"]["T2"]
        self.assertEqual((wire["now"], wire["first"]), ("lead", None))

    def test_a_decision_on_an_older_verdict_does_nothing(self):
        self.unsure(*[SPLIT2] * 2, RED2)
        old = self.mentor.last
        self.check()
        self.assertFalse(self.mentor.approve("Maria", old))
        self.assertFalse(self.mentor.reject("Maria", old))
        self.assertEqual(self.saved()["decisions"], [])

    def test_nothing_to_settle_on_a_sure_verdict(self):
        self.start(look(T3="red wire"))
        self.assertEqual(self.mentor.unsure(), {})
        self.check()
        self.assertEqual(self.mentor.last.state, "FAIL")
        self.assertFalse(self.approve())
        self.assertEqual(self.mentor.step.id, 1)

    def test_wrong_sends_the_step_back_until_the_next_check(self):
        self.unsure(*[SPLIT2] * 2, RED2)
        self.assertTrue(self.mentor.reject("Maria", self.mentor.last))
        self.assertEqual(self.mentor.step.id, 1)
        self.assertEqual(self.state(), "sent_back")
        self.assertEqual(self.mentor.unsure(), {})   # no second thoughts without a fresh look
        self.check()
        self.assertEqual(self.mentor.step.id, 2)
        row = self.saved()["steps"][0]
        self.assertEqual((row["result"], row["by"]), ("PASSED", "camera"))
        self.assertIn("Wrong: found by Maria at terminal 2", row["problems"])


class PanelTests(Settling):
    def panel(self, people=True):
        with mock.patch.object(leads, "ROUNDS", 1), tempfile.TemporaryDirectory() as d:
            leads.add("Maria", "4821", Path(d) / "l.json")
            known = leads.load(Path(d) / "l.json") if people else []
        rounds = mock.patch.object(leads, "ROUNDS", 1)
        rounds.start()
        self.addCleanup(rounds.stop)
        self.screen.panel = OverridePanel(self.mentor, known, clock=lambda: self.now)
        self.said = []
        self.mentor._out = lambda text, **kw: self.said.append(text)
        return self.screen.panel

    def type(self, text):
        for c in text:
            self.screen.panel.key(ord(c))
        self.screen.panel.key(ENTER[0])

    def test_pin_then_yes(self):
        self.unsure(*[SPLIT2] * 3)
        panel = self.panel()
        self.assertEqual(self.state(), "unsure")
        panel.open()
        self.assertEqual(self.state(), "pin")
        panel.key(ord("y"))   # not signed in yet
        self.assertEqual(self.mentor.step.id, 1)
        self.type("4821")
        self.assertEqual(self.state(), "decide")
        self.assertEqual(self.screen.card(View(True, "clear"))[1], "Maria")
        panel.key(ord("n"))   # the worker's key does nothing here
        self.assertFalse(self.mentor.wanted)
        panel.key(ord("y"))
        self.assertEqual((self.mentor.step.id, panel.active), (1, False))   # a fresh look first
        self.settle()
        self.assertEqual(self.mentor.step.id, 2)

    def test_pin_then_no_and_escape(self):
        self.unsure(*[SPLIT2] * 2)
        panel = self.panel()
        panel.open()
        self.type("4821")
        panel.key(ESC)
        self.assertFalse(panel.active)
        self.assertEqual(self.state(), "unsure")
        panel.open()
        self.assertEqual(panel.stage, "pin")   # the PIN again, for every decision
        self.type("4821")
        panel.key(ord("x"))
        self.assertEqual(self.state(), "sent_back")
        panel.open()
        self.assertFalse(panel.active)

    def test_wrong_pins_lock_the_panel_for_a_while(self):
        self.unsure(*[SPLIT2] * 2)
        panel = self.panel()
        panel.open()
        for _ in range(MAX_WRONG):
            self.type("0000")
        self.assertFalse(panel.active)
        panel.open()
        self.assertFalse(panel.active)
        self.now += LOCK_S + 1
        panel.open()
        self.assertTrue(panel.active)

    def test_it_closes_when_left_or_when_the_verdict_is_gone(self):
        self.unsure(*[SPLIT2] * 2)
        panel = self.panel()
        panel.open()
        self.type("4821")
        self.now += IDLE_S + 1
        self.assertFalse(panel.active)
        panel.open()
        self.mentor.camera_lost()
        self.assertFalse(panel.active)

    def test_it_says_why_it_will_not_open(self):
        self.unsure(*[SPLIT2] * 2)
        self.panel(people=False).open()
        self.assertEqual(self.said, ["No leads are set up yet."])
        self.start()
        self.panel().open()
        self.assertEqual(self.said, ["Nothing here for a lead to settle."])

    def test_no_mentor_key_or_voice_word_reaches_an_approval(self):
        self.unsure(*[SPLIT2] * 2)
        with mock.patch.object(self.mentor, "approve") as approve:
            for k in "oOyYxXc":
                self.mentor.key(k)
        approve.assert_not_called()
        self.assertEqual(self.mentor.step.id, 1)


class RecordFileTests(Settling):
    def test_the_event_log_and_pdf_are_written(self):
        self.unsure(*[SPLIT2] * 3, SPLIT2_BLUE3)
        self.approve("Maria <b>")   # markup in a name is text
        self.check()
        folder = self.root / "Pump-panel-A/0001"
        self.assertTrue((folder / "record.pdf").read_bytes().startswith(b"%PDF"))
        self.assertEqual(json.loads((folder / "record.json").read_text(encoding="utf-8"))["result"], PASSED_BY_LEAD)


if __name__ == "__main__":
    unittest.main()
