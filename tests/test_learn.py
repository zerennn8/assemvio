"""assemvio/learn.py: key L, one look + typed narration -> config/plan_learned.json. Fakes only: no camera, no API."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from assemvio.board import Board
from assemvio.budget import DailyBudget
from assemvio.crosscheck import Look
from assemvio.learn import LEARN_PROMPTS, Learner, merge, observed_map, plain, question_for
from assemvio.mentor import View
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan


def obs(parts, scores=None, occluded=()):
    return Observation({s: Seen(p, 0.0) for s, p in parts.items()}, set(occluded), dict(scores or {}))


def look(sam, colour=None, scores=None, occluded=()):
    return Look(obs(sam, scores, occluded), obs(sam if colour is None else colour))


class ObservedMapTests(unittest.TestCase):
    def test_one_prompt_per_allowed_colour_at_most_three(self):
        self.assertEqual(LEARN_PROMPTS, ("red wire", "blue wire", "yellow wire"))

    def test_agreeing_witnesses_give_the_map(self):
        m, unsure = observed_map(look({"T2": "red wire", "T3": "blue wire"}))
        self.assertEqual(m, {"T2": "red wire", "T3": "blue wire"})
        self.assertEqual(unsure, [])

    def test_a_bare_sam_wire_is_unsure_even_when_colour_names_one(self):
        # Neither witness resolves the other: the colour witness's red is not copied onto SAM's bare wire.
        m, unsure = observed_map(look({"T5": "wire"}, colour={"T5": "yellow wire"}))
        self.assertEqual((m, unsure), ({}, ["T5"]))

    def test_low_score_disagreement_occlusion_and_no_colour_are_unsure(self):
        self.assertEqual(observed_map(look({"T2": "red wire"}, scores={"T2": 0.2}))[1], ["T2"])
        self.assertEqual(observed_map(look({"T3": "red wire"}, colour={"T3": "blue wire"}))[1], ["T3"])
        self.assertEqual(observed_map(look({}, colour={"T4": "red wire"}))[1], ["T4"])   # colour-only wire
        self.assertEqual(observed_map(look({"T1": "red wire"}, occluded={"T6"}))[1], ["T6"])
        self.assertEqual(observed_map(look({"T5": "wire"}, colour={}))[1], ["T5"])        # no colour at all

    def test_the_question_for_an_unsure_wire(self):
        self.assertEqual(question_for("T3", True), "T3: I see a wire, not sure of colour. Type red/blue/yellow.")
        self.assertEqual(question_for("T6", False), "T6: I can't tell what is there. Type red/blue/yellow, or none.")


def step(slot, part, why="", verification="visual"):
    place = [{"slot": slot, "part": part}] if slot else []
    return {"id": 0, "instruction": "", "place": place, "verification": verification, "why": why}


class MergeTests(unittest.TestCase):
    def test_part_names_compare_case_insensitively(self):
        # Glimmer wrote "Red wire"; the camera saw "red wire". Same part: no warning, nothing left out or added.
        compiled = {"steps": [step("T2", "Red wire", "Red is +."), step("T3", " BLUE Wire ", "")]}
        plan, warnings = merge({"T2": "red wire", "T3": "blue wire"}, compiled)
        self.assertEqual(warnings, [])
        self.assertEqual([(s["place"], s["instruction"]) for s in plan["steps"]],
                         [([{"slot": "T2", "part": "red wire"}], "Red wire into terminal 2."),
                          ([{"slot": "T3", "part": "blue wire"}], "Blue wire into terminal 3.")])

    def test_a_different_colour_still_warns_whatever_the_case(self):
        plan, warnings = merge({"T3": "red wire"}, {"steps": [step("T3", "Blue wire")]})
        self.assertEqual(warnings, ["T3 has red wire, not blue wire."])

    def test_a_moved_wire_is_found_whatever_the_case(self):
        plan, warnings = merge({"T3": "red wire"}, {"steps": [step("T4", "RED WIRE", "why")]})
        self.assertEqual(warnings, ["You said T4, I saw T3. Using T3."])

    def test_matching_narration_keeps_its_order_and_whys(self):
        compiled = {"steps": [step("T3", "blue wire", "Blue is the return."), step("T2", "red wire", "Red is +.")]}
        plan, warnings = merge({"T2": "red wire", "T3": "blue wire"}, compiled)
        self.assertEqual(warnings, [])
        self.assertEqual(plan, {"steps": [
            {"id": 1, "instruction": "Blue wire into terminal 3.", "place": [{"slot": "T3", "part": "blue wire"}],
             "verification": "visual", "why": "Blue is the return."},
            {"id": 2, "instruction": "Red wire into terminal 2.", "place": [{"slot": "T2", "part": "red wire"}],
             "verification": "visual", "why": "Red is +."}]})

    def test_wrong_terminal_in_the_narration_observed_wins_with_a_warning(self):
        plan, warnings = merge({"T3": "red wire"}, {"steps": [step("T4", "red wire", "why")]})
        self.assertEqual(plan["steps"][0]["place"], [{"slot": "T3", "part": "red wire"}])
        self.assertEqual(plan["steps"][0]["why"], "why")
        self.assertEqual(warnings, ["You said T4, I saw T3. Using T3."])

    def test_wrong_colour_in_the_narration_observed_wins_with_a_warning(self):
        plan, warnings = merge({"T3": "red wire"}, {"steps": [step("T3", "blue wire")]})
        self.assertEqual(plan["steps"][0]["place"], [{"slot": "T3", "part": "red wire"}])
        self.assertEqual(warnings, ["T3 has red wire, not blue wire."])

    def test_an_exact_match_keeps_its_terminal_from_an_earlier_contradiction(self):
        # "red into 4" (wrong) comes first, "red into 2" (right) later: T2 stays with the right step.
        compiled = {"steps": [step("T4", "red wire"), step("T2", "red wire")]}
        plan, warnings = merge({"T2": "red wire", "T5": "red wire"}, compiled)
        self.assertEqual([s["place"][0]["slot"] for s in plan["steps"]], ["T5", "T2"])
        self.assertEqual(warnings, ["You said T4, I saw T5. Using T5."])

    def test_unmentioned_wires_are_appended_in_terminal_order(self):
        plan, warnings = merge({"T6": "yellow wire", "T1": "blue wire", "T3": "red wire"},
                               {"steps": [step("T3", "red wire")]})
        self.assertEqual([s["place"][0]["slot"] for s in plan["steps"]], ["T3", "T1", "T6"])
        self.assertEqual([s["id"] for s in plan["steps"]], [1, 2, 3])
        self.assertEqual(warnings, ["Added blue wire in T1 as step 2.", "Added yellow wire in T6 as step 3."])

    def test_a_narrated_wire_not_seen_is_left_out_and_human_steps_stay(self):
        compiled = {"steps": [step("T2", "red wire"), step(None, None, "So it can't pull out.", "human")]}
        compiled["steps"][1]["instruction"] = "Tighten both screws."
        plan, warnings = merge({}, compiled)
        self.assertEqual(plan["steps"], [{"id": 1, "instruction": "Tighten both screws.", "place": [],
                                          "verification": "human", "why": "So it can't pull out."}])
        self.assertEqual(warnings, ["No red wire in T2. Left it out."])


ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
CLEAR, HAND = View(True, "clear"), View(False, "hand in view")


class Rig:
    """A fake camera look and a fake compiler drawing from one fake daily ledger (DailyBudget on a temp file)."""

    def __init__(self, tmp, sam, colour=None, scores=None, compiled=None):
        self.ledger = DailyBudget(100, ledger=Path(tmp) / "calls.json", today=lambda: "2026-10-30")
        self.look_result = look(sam, colour, scores)
        self.compiled = compiled if compiled is not None else {"steps": []}
        self.said, self.sam_calls, self.compile_calls = [], 0, 0
        self.path = Path(tmp) / "plan_learned.json"
        self.t = 100.0

    def look(self, frame, prompts):
        for _ in prompts:   # one paid SAM call per prompt
            self.ledger.spend("SAM")
            self.sam_calls += 1
        return self.look_result

    def ask(self, messages, image=None, json_schema=None):
        self.ledger.spend("compile")
        self.compile_calls += 1
        return SimpleNamespace(text=json.dumps(self.compiled), data=self.compiled)

    def learner(self):
        return Learner(BOARD, look=self.look, speak=self.said.append, ask=self.ask, path=self.path,
                       clock=lambda: self.t)


def placed(slot, part, why=""):
    s = {"id": 1, "instruction": f"{part} into terminal {slot[1:]}.", "place": [{"slot": slot, "part": part}],
         "verification": "visual"}
    if why:
        s["why"] = why
    return s


class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_learn(self, rig, narration, view=CLEAR):
        lr = rig.learner()
        started = lr.start(object(), view)
        return lr, started, (lr.finish(narration) if started else None)

    def test_matching_narration_gives_the_right_plan(self):
        compiled = {"steps": [placed("T2", "red wire", "Red is +."), placed("T3", "blue wire", "Blue returns.")]}
        compiled["steps"][1]["id"] = 2
        rig = Rig(self.tmp.name, {"T2": "red wire", "T3": "blue wire"}, compiled=compiled)
        lr, started, result = self.run_learn(rig, "Red into 2 because it's plus, then blue into 3, the return.")
        self.assertTrue(started)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.plan, {"steps": [
            {"id": 1, "instruction": "Red wire into terminal 2.", "place": [{"slot": "T2", "part": "red wire"}],
             "verification": "visual", "why": "Red is +."},
            {"id": 2, "instruction": "Blue wire into terminal 3.", "place": [{"slot": "T3", "part": "blue wire"}],
             "verification": "visual", "why": "Blue returns."}]})
        self.assertEqual(result.warnings, [])
        self.assertEqual(json.loads(rig.path.read_text()), result.plan)   # saved, and it loads as a Plan
        Plan.load(rig.path, BOARD)

    def test_success_says_learned_n_steps_and_shows_one_line_per_step_for_5_s(self):
        compiled = {"steps": [placed("T2", "red wire", "Red is +.")]}
        rig = Rig(self.tmp.name, {"T2": "red wire", "T3": "blue wire"}, compiled=compiled)
        lr, _, result = self.run_learn(rig, "Red into 2, it's plus.")
        self.assertEqual(rig.said[-1], "Learned 2 steps.")
        self.assertEqual(lr.lines, ["1. Red wire into terminal 2.  Why: Red is +.", "2. Blue wire into terminal 3."])
        rig.t = 104.9
        self.assertEqual(lr.showing, lr.lines)
        rig.t = 105.1
        self.assertEqual(lr.showing, [])

    def test_the_saved_plan_runs_novice_mode_unchanged(self):
        # mentor_demo --plan config/plan_learned.json: Plan.load + Mentor, exactly as for plan_demo.json.
        from assemvio.mentor import Mentor
        rig = Rig(self.tmp.name, {"T2": "red wire", "T3": "blue wire"})
        self.run_learn(rig, "")
        said = []
        mentor = Mentor(Plan.load(rig.path, BOARD), perceive=None, speak=said.append, answer=lambda *a, **k: "")
        mentor.start()
        self.assertEqual((mentor.step.id, said), (1, ["Red wire into terminal 2."]))

    def test_plan_demo_json_is_never_the_target(self):
        with self.assertRaises(ValueError):
            Learner(BOARD, look=None, speak=None, path=ROOT / "config" / "plan_demo.json")

    def test_contradiction_keeps_observed_and_warns(self):
        rig = Rig(self.tmp.name, {"T3": "red wire"}, compiled={"steps": [placed("T4", "red wire")]})
        lr, _, result = self.run_learn(rig, "Red into terminal 4.")
        self.assertTrue(result.ok)
        self.assertEqual(result.plan["steps"][0]["place"], [{"slot": "T3", "part": "red wire"}])
        self.assertIn("You said T4, I saw T3. Using T3.", result.warnings)
        self.assertIn("You said T4, I saw T3. Using T3.", rig.said)

    def test_unsure_terminal_is_asked_on_screen_and_nothing_is_saved_until_answered(self):
        rig = Rig(self.tmp.name, {"T2": "red wire", "T3": "yellow wire"}, colour={"T2": "red wire", "T3": "blue wire"})
        lr, started, result = self.run_learn(rig, "Red into 2, yellow into 3.")
        self.assertTrue(started)
        self.assertEqual(lr.question, "T3: I see a wire, not sure of colour. Type red/blue/yellow.")
        self.assertTrue(result.pending)
        self.assertFalse(result.ok)
        self.assertFalse(rig.path.exists())
        self.assertEqual(rig.compile_calls, 0)          # nothing is compiled for a look that isn't settled
        self.assertFalse(lr.answer("purple"))           # not one of red/blue/yellow/none: the question stays
        self.assertEqual(lr.question[:3], "T3:")
        self.assertFalse(lr.finish().ok)                # still unresolved: still nothing saved
        self.assertFalse(rig.path.exists())
        self.assertTrue(lr.answer("Yellow"))
        self.assertIsNone(lr.question)
        done = lr.finish()                              # the narration typed earlier is reused
        self.assertTrue(done.ok, done.errors)
        self.assertEqual([p["part"] for s in done.plan["steps"] for p in s["place"]], ["red wire", "yellow wire"])
        self.assertTrue(rig.path.exists())

    def test_none_leaves_an_unsure_terminal_empty(self):
        rig = Rig(self.tmp.name, {"T2": "red wire"}, colour={"T2": "red wire", "T4": "red wire"})   # colour-only T4
        lr, _, result = self.run_learn(rig, "")
        self.assertEqual(lr.question[:3], "T4:")
        self.assertTrue(lr.answer("none"))
        done = lr.finish()
        self.assertEqual([p["slot"] for s in done.plan["steps"] for p in s["place"]], ["T2"])

    def test_cancel_forgets_the_questions(self):
        rig = Rig(self.tmp.name, {"T3": "wire"})
        lr, _, _ = self.run_learn(rig, "")
        lr.cancel()
        self.assertIsNone(lr.question)
        self.assertEqual(lr.finish().errors, ["press L first"])

    def test_a_wire_at_t7_is_saved(self):
        # T7 is a real hole on the 8-way block (hardware.TERMINALS), though not a zone on the paper board.
        rig = Rig(self.tmp.name, {"T7": "red wire"})
        lr, _, result = self.run_learn(rig, "")
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(json.loads(rig.path.read_text())["steps"][0]["place"], [{"slot": "T7", "part": "red wire"}])

    def test_failing_compiler_falls_back_to_a_camera_only_plan(self):
        from assemvio.budget import BudgetExceeded
        from assemvio.compile_text import CompileError
        from assemvio.plan import PlanError
        for exc in (CompileError("bad json"), PlanError("bad plan"), ConnectionError("down"), BudgetExceeded("out")):
            with self.subTest(exc=type(exc).__name__):
                rig = Rig(self.tmp.name, {"T5": "blue wire", "T2": "red wire"})
                rig.ask = lambda *a, **k: (_ for _ in ()).throw(exc)
                lr, _, result = self.run_learn(rig, "Red into 2, then blue into 5.")
                self.assertTrue(result.ok, result.errors)
                self.assertEqual(result.plan, {"steps": [
                    {"id": 1, "instruction": "Red wire into terminal 2.", "place": [{"slot": "T2", "part": "red wire"}],
                     "verification": "visual", "why": ""},
                    {"id": 2, "instruction": "Blue wire into terminal 5.", "place": [{"slot": "T5", "part": "blue wire"}],
                     "verification": "visual", "why": ""}]})
                self.assertEqual(json.loads(rig.path.read_text()), result.plan)
                self.assertEqual(rig.said, ["Camera only. Learned 2 steps."])
                self.assertEqual(lr.showing[0], "Couldn't use narration. Learned 2 steps from the camera.")
                self.assertEqual(result.warnings, [])

    def test_fallback_with_one_wire_and_nothing_to_save(self):
        rig = Rig(self.tmp.name, {"T3": "red wire"})
        rig.ask = lambda *a, **k: 1 / 0
        _, _, result = self.run_learn(rig, "Red into 3.")
        self.assertEqual(rig.said, ["Camera only. Learned 1 step."])
        empty = tempfile.TemporaryDirectory()
        self.addCleanup(empty.cleanup)
        rig = Rig(empty.name, {})
        rig.ask = lambda *a, **k: 1 / 0
        _, _, result = self.run_learn(rig, "Nothing.")
        self.assertFalse(result.ok)       # no wires seen: validate_plan refuses an empty plan, nothing saved
        self.assertFalse(rig.path.exists())

    def test_invalid_plan_saves_nothing_and_shows_the_errors(self):
        # T9 is not a terminal on the 8-way block: validate_plan refuses it.
        rig = Rig(self.tmp.name, {"T9": "red wire"})
        lr, _, result = self.run_learn(rig, "")
        self.assertFalse(result.ok)
        self.assertTrue(any("T9" in e for e in result.errors), result.errors)
        self.assertEqual(lr.lines, ["Terminal 9 isn't on this block."])
        self.assertFalse(rig.path.exists())

    def test_hand_in_view_makes_no_call(self):
        rig = Rig(self.tmp.name, {"T2": "red wire"})
        lr, started, _ = self.run_learn(rig, "Red into 2.", view=HAND)
        self.assertFalse(started)
        self.assertEqual(rig.sam_calls, 0)
        self.assertEqual(rig.said, ["Can't look yet. Press L again."])

    def test_one_learn_is_at_most_three_sam_calls_and_one_compile_call(self):
        rig = Rig(self.tmp.name, {"T2": "red wire", "T5": "yellow wire"},
                  compiled={"steps": [placed("T2", "red wire")]})
        self.run_learn(rig, "Red into 2.")
        self.assertEqual((rig.sam_calls, rig.compile_calls), (3, 1))
        self.assertLessEqual(rig.ledger.used, 4)

    def test_empty_narration_makes_no_compile_call(self):
        rig = Rig(self.tmp.name, {"T2": "red wire"})
        _, _, result = self.run_learn(rig, "  ")
        self.assertEqual(rig.compile_calls, 0)
        self.assertTrue(result.ok)
        self.assertEqual(result.plan["steps"][0]["place"], [{"slot": "T2", "part": "red wire"}])


if __name__ == "__main__":
    unittest.main()


FIXTURE_FRAMES = [ROOT / "frames" / f"learn_20261030-{t}.png" for t in ("121804", "121816")]


@unittest.skipUnless(all(f.is_file() for f in FIXTURE_FRAMES) and (ROOT / "cache" / "sam").is_dir(),
                     "needs the Oct 30 learn frames and their cached SAM replies (both gitignored)")
class Oct30FixtureTests(unittest.TestCase):
    """Real frames, truth: red T1, yellow T3, blue T8. SAM replies replay from cache/sam: 0 calls, 0 dollars."""

    def look_at(self, path):
        import cv2
        from assemvio.block import Block
        from assemvio.colour import colour_observation
        from assemvio.perceive import SamClient
        from assemvio.vision import photo

        def no_network(*a, **k):
            raise AssertionError("a cache miss would be a paid SAM call")
        sam = SamClient(post=no_network, env={"MAX_API_CALLS": "0"})   # a budget of zero: replay only
        block = Block.load()
        orig, photo.segment = photo.segment, sam.segment
        try:
            obs, _, norm, _, pose = photo.perceive(cv2.imread(str(path)), BOARD, LEARN_PROMPTS, block=block)
        finally:
            photo.segment = orig
        colour, _ = colour_observation(norm, pose, block, photo.SEG_PX_PER_MM)
        return Look(obs, colour)

    def test_yellow_t3_is_read_by_both_witnesses(self):
        # Nov 2: the colour witness's yellow range (H 20-35) missed this wire (H ~16), so T3 used to be UNSURE
        # here. It now sees yellow at T3 and agrees with SAM. On the first frame colour also reads a red patch
        # at T2 (SAM sees no wire there): that split stays UNSURE.
        for path, unsure_expected in zip(FIXTURE_FRAMES, (["T2"], [])):
            with self.subTest(frame=path.name):
                look = self.look_at(path)
                self.assertEqual(look.sam.occupied["T3"].part, "yellow wire")   # the query's colour is kept
                self.assertEqual(look.colour.occupied["T3"].part, "yellow wire")
                observed, unsure = observed_map(look)
                self.assertEqual(unsure, unsure_expected)
                self.assertEqual({s: p for s, p in observed.items() if s in ("T1", "T3", "T8")},
                                 {"T1": "red wire", "T3": "yellow wire", "T8": "blue wire"})

    def test_the_learner_asks_about_the_split_t2_and_saves_only_after_the_answer(self):
        look = self.look_at(FIXTURE_FRAMES[0])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        said = []
        lr = Learner(BOARD, look=lambda f, p: look, speak=said.append, ask=lambda *a, **k: 1 / 0,
                     path=Path(tmp.name) / "plan_learned.json")
        self.assertTrue(lr.start(object(), View(True, "clear")))
        self.assertTrue(lr.finish("").pending)
        self.assertEqual(lr.question, "T2: I see a wire, not sure of colour. Type red/blue/yellow.")
        self.assertFalse((Path(tmp.name) / "plan_learned.json").exists())
        self.assertTrue(lr.answer("none"))
        done = lr.finish()
        self.assertEqual({p["slot"]: p["part"] for s in done.plan["steps"] for p in s["place"]},
                         {"T1": "red wire", "T3": "yellow wire", "T8": "blue wire"})


class SpeechTests(unittest.TestCase):
    """LX-4: spoken lines are at most 8 words; the plan and the long reasons are on screen only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_the_plan_is_read_out_as_a_count_and_shown_in_full(self):
        compiled = {"steps": [placed("T2", "red wire", "Red is +."), placed("T3", "blue wire", "Blue returns."),
                              placed("T4", "yellow wire")]}
        for i, st in enumerate(compiled["steps"], 1):
            st["id"] = i
        rig = Rig(self.tmp.name, {"T2": "red wire", "T3": "blue wire", "T4": "yellow wire"}, compiled=compiled)
        lr = rig.learner()
        lr.start(object(), CLEAR)
        result = lr.finish("Red, blue, yellow.")
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(rig.said, ["Learned 3 steps."])
        self.assertEqual(len(lr.showing), 3)
        self.assertIn("Red wire into terminal 2.  Why: Red is +.", lr.showing[0])

    def test_no_spoken_line_is_longer_than_eight_words(self):
        def run(sam, narration, compiled=None, colour=None, view=CLEAR, ask=None):
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            rig = Rig(tmp.name, sam, colour=colour, compiled=compiled)
            lr = rig.learner()
            if ask:
                rig.ask = ask
                lr = rig.learner()
            if lr.start(object(), view):
                lr.finish(narration)
            return rig.said, lr
        contradicting = {"steps": [step("T4", "blue wire"), step("T6", "yellow wire")]}
        said = []
        said += run({"T3": "red wire"}, "x", contradicting)[0]                       # wrong terminal, wrong colour, not seen
        said += run({"T3": "red wire", "T5": "blue wire"}, "x", {"steps": [step("T3", "blue wire")]})[0]
        said += run({"T2": "red wire"}, "", view=View(False, "paper patch occluded (std 20 > 12)"))[0]
        said += run({"T2": "red wire"}, "x", ask=lambda *a, **k: 1 / 0)[0]           # camera-only
        said += run({}, "")[0]                                                       # empty plan
        self.assertGreaterEqual(len(said), 5)
        for line in said:
            self.assertLessEqual(len(line.split()), 8, line)

    def test_a_long_reason_for_not_looking_is_on_screen_only(self):
        rig = Rig(self.tmp.name, {"T2": "red wire"})
        lr = rig.learner()
        self.assertFalse(lr.start(object(), View(False, "paper patch occluded (std 20 > 12)")))
        self.assertEqual(rig.said, ["Can't look yet. Press L again."])
        self.assertEqual(lr.showing, ["Can't look yet: paper patch occluded (std 20 > 12)."])

    def test_say_cuts_after_the_last_sentence_that_fits(self):
        rig = Rig(self.tmp.name, {})
        lr = rig.learner()
        lr._say("One two three. Four five six seven. Eight nine ten.")
        lr._say("a b c d e f g h i j")
        self.assertEqual(rig.said, ["One two three. Four five six seven.", "a b c d e f g h"])


class ZoomedOutTests(unittest.TestCase):
    def test_l_is_refused_with_no_sam_call_and_the_zoom_is_named(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rig = Rig(tmp.name, {"T2": "red wire"})
        lr = rig.learner()
        started = lr.start(object(), View(False, "Camera zoomed out: fix zoom", zoomed_out=True))
        self.assertFalse(started)
        self.assertEqual((rig.sam_calls, rig.ledger.used), (0, 0))
        self.assertEqual(rig.said, ["Camera zoomed out: fix zoom"])
        self.assertEqual(lr.showing, ["Camera zoomed out: fix zoom"])


class PlainWordsTests(unittest.TestCase):
    """LX-7: what is shown after a refused learn is plain words, never validate_plan's raw text."""

    def test_an_empty_plan_says_there_are_no_wires(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rig = Rig(tmp.name, {})
        lr = rig.learner()
        lr.start(object(), CLEAR)
        result = lr.finish("")
        self.assertFalse(result.ok)
        self.assertEqual(lr.showing, ["I don't see any wires yet. Build it first, then press L."])
        self.assertEqual(rig.said, ["Plan not saved."])

    def test_each_known_error_has_plain_words(self):
        for raw, plain_text in [
            ("plan needs a non-empty 'steps' list", "I don't see any wires yet. Build it first, then press L."),
            ("step 1 placement 1: terminal 'T9' is not one of ['T1', 'T2']", "Terminal 9 isn't on this block."),
            ("step 2 placement 1: colour 'orange' is not one of ['red', 'blue', 'yellow']",
             "I can only check red, blue and yellow wires."),
            ("step 1 placement 1: a wire needs a colour from ['red', 'blue', 'yellow']",
             "I can only check red, blue and yellow wires."),
            ("step 1 placement 1: Colour black can't be verified on this rig.", "I can't check black wires."),
            ("step 1 placement 1: Colour green can't be verified on this rig.", "I can't check green wires."),
            ("step 3: slot 'T4' is already filled by an earlier step", "Terminal 4 is used twice."),
            ("step 1: 'id' must be an integer, got 'a'", "I couldn't make a plan from that. Build it again, then press L."),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(plain([raw]), [plain_text])

    def test_repeats_are_said_once_and_nothing_raw_leaks(self):
        raw = ["step 1 placement 1: colour 'orange' is not one of ['red']", "step 2 placement 1: colour 'pink' is not one of ['red']"]
        self.assertEqual(plain(raw), ["I can only check red, blue and yellow wires."])
        for line in plain(["step 9: something odd: {'x': 1}"]):
            self.assertNotIn("step", line)
            self.assertNotIn("{", line)
