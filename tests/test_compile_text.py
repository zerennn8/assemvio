"""assemvio/compile_text.py: expert narration -> plan JSON (plan_example.json format), schema-checked."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from assemvio.board import Board
from assemvio.compile_text import PLAN_SCHEMA, SYSTEM, CompileError, check_schema, compile_plan
from assemvio.plan import PlanError

ROOT = Path(__file__).resolve().parent.parent
BOARD = Board.load(ROOT / "config" / "board_paper.json")
NARRATION = "First the red wire goes into terminal 2. Then blue into terminal 3."
DEMO = json.loads((ROOT / "config" / "plan_demo.json").read_text())


class FakeAsk:
    """Stands in for local_llm.ask (or a local the local model): returns `data` as the structured reply."""

    def __init__(self, data):
        self.data, self.calls = data, []

    def __call__(self, messages, image=None, json_schema=None):
        self.calls.append({"messages": messages, "json_schema": json_schema})
        return SimpleNamespace(text=json.dumps(self.data), data=self.data)


class CompileTests(unittest.TestCase):
    def test_the_demo_narration_compiles_to_plan_demo_json(self):
        ask = FakeAsk(DEMO)
        self.assertEqual(compile_plan(NARRATION, BOARD, ask=ask), DEMO)
        call = ask.calls[0]
        self.assertEqual(call["json_schema"], {"name": "Plan", "schema": PLAN_SCHEMA})
        self.assertEqual(call["messages"][0], {"role": "system", "content": SYSTEM})
        self.assertIn(NARRATION, call["messages"][1]["content"])
        self.assertIn("T1, T2, T3, T4, T5, T6, T7, T8", call["messages"][1]["content"])   # hardware.TERMINALS

    def test_output_is_canonical(self):
        # Key order, ids 1..n and empty optional fields are fixed by code, not left to the model.
        messy = {"steps": [{"verification": "visual", "place": [{"part": "red wire", "slot": "T2"}],
                            "instruction": "Red wire into terminal 2.", "id": 7}]}
        out = compile_plan(NARRATION, BOARD, ask=FakeAsk(messy))
        self.assertEqual(json.dumps(out), json.dumps({"steps": [{"id": 1, "instruction": "Red wire into terminal 2.",
                                                                 "place": [{"slot": "T2", "part": "red wire"}],
                                                                 "verification": "visual"}]}))

    def test_a_why_per_step_is_asked_for_and_kept(self):
        # Learn mode (assemvio/learn.py) keeps the narration's one-line reason for each step.
        self.assertIn("why", PLAN_SCHEMA["properties"]["steps"]["items"]["properties"])
        self.assertIn("why", SYSTEM)
        data = {"steps": [{"id": 1, "instruction": "Red wire into terminal 2.", "why": "Red carries +.",
                           "place": [{"slot": "T2", "part": "red wire"}], "verification": "visual"}]}
        out = compile_plan(NARRATION, BOARD, ask=FakeAsk(data))
        self.assertEqual(out["steps"][0]["why"], "Red carries +.")

    def test_an_unknown_slot_is_refused(self):
        bad = {"steps": [{"id": 1, "instruction": "Red wire into terminal 9.",
                          "place": [{"slot": "T9", "part": "red wire"}], "verification": "visual"}]}
        with self.assertRaises(PlanError):
            compile_plan(NARRATION, BOARD, ask=FakeAsk(bad))

    def test_a_wrong_shape_is_refused(self):
        for bad in ({"steps": []}, {"plan": []}, {"steps": [{"id": 1, "instruction": "x", "place": [],
                                                              "verification": "maybe"}]},
                    {"steps": [{"id": 1, "instruction": 3, "place": [], "verification": "human"}]}):
            with self.assertRaises((CompileError, PlanError)):
                compile_plan(NARRATION, BOARD, ask=FakeAsk(bad))

    def test_reply_without_parsed_json_falls_back_to_text(self):
        reply = lambda messages, image=None, json_schema=None: SimpleNamespace(text=json.dumps(DEMO), data=None)
        self.assertEqual(compile_plan(NARRATION, BOARD, ask=reply), DEMO)


def human(instruction, **extra):
    return {"id": 1, "instruction": instruction, "place": [], "verification": "human", **extra}


def compiled(*steps):
    data = {"steps": [{**s, "id": i} for i, s in enumerate(steps, 1)]}
    return compile_plan(NARRATION, BOARD, ask=FakeAsk(data))["steps"]


class WireStepMarkedHumanTests(unittest.TestCase):
    """Qwen3.5 9B, first real run (Dec 22): both wire steps came back "human" with nothing placed, so the camera
    would never have checked them."""

    def test_the_real_reply_gives_the_demo_plan(self):
        self.assertEqual(compiled(human("Red wire into terminal 2."), human("Blue wire into terminal 3.")),
                         DEMO["steps"])

    def test_the_why_is_kept(self):
        self.assertEqual(compiled(human("Red wire into terminal 2.", why="it's power."))[0]["why"], "it's power.")

    def test_common_wordings_are_read(self):
        for text in ("red into T2", "Put the red wire into terminal 2.", "The red wire goes into terminal 2",
                     "Insert red wire in terminal 2."):
            step = compiled(human(text))[0]
            self.assertEqual((step["place"], step["verification"]),
                             ([{"slot": "T2", "part": "red wire"}], "visual"), text)

    def test_real_human_steps_stay_human(self):
        for text in ("Tighten the screws.", "Tighten the red wire in terminal 2.", "Tug the blue wire.",
                     "Check that the red wire is in terminal 2."):
            step = compiled(human(text))[0]
            self.assertEqual((step["place"], step["verification"]), ([], "human"), text)

    def test_a_placement_marked_human_is_checked_by_the_camera(self):
        step = compiled(human("Red wire into terminal 2.") | {"place": [{"slot": "T2", "part": "red wire"}]})[0]
        self.assertEqual(step["verification"], "visual")

    def test_a_visual_step_with_nothing_to_look_at_is_refused(self):
        with self.assertRaises(CompileError):
            compiled(human("Do the wiring.") | {"verification": "visual"})

    def test_a_terminal_not_on_the_block_and_an_uncheckable_colour_are_still_refused(self):
        for text in ("Red wire into terminal 9.", "Black wire into terminal 2."):
            with self.assertRaises(PlanError):
                compiled(human(text))


class SchemaTests(unittest.TestCase):
    def test_plan_files_pass_the_schema(self):
        for name in ("plan_demo.json", "plan_example.json"):
            check_schema(json.loads((ROOT / "config" / name).read_text()))

    def test_missing_keys_fail(self):
        with self.assertRaises(CompileError):
            check_schema({"steps": [{"id": 1, "place": [], "verification": "human"}]})


if __name__ == "__main__":
    unittest.main()
