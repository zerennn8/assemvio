"""assemvio/answer.py: the model explains what the verifier decided; a guard keeps it to what was seen or planned."""
import json
import unittest
from types import SimpleNamespace

import numpy as np

from assemvio.answer import NOT_SURE, SYSTEM, answer, build_context, guard
from assemvio.answer import messages_for
from assemvio.budget import BudgetExceeded
from assemvio.crosscheck import Look
from assemvio.observe import Observation, Seen
from assemvio.plan import Placement, Step
from assemvio.local_llm import LocalModelError
from assemvio.verifier import Verdict

STEP = Step(2, "Blue wire into terminal 4.", {"T4": Placement("blue wire")}, "visual")
EXPECTED = {"T2": "red wire", "T4": "blue wire"}


def obs(**slots):
    return Observation({s: Seen(p, 90.0) for s, p in slots.items()}, set())


LOOK = Look(obs(T2="red wire", T3="blue wire"), obs(T2="red wire", T3="blue wire"))
VERDICT = Verdict("FAIL", errors=[{"slot": "T3", "kind": "unexpected", "expected": None, "observed": "blue wire"}],
                  missing=["T4"], reason="mistake seen by both", expected=EXPECTED)
CTX = build_context(STEP, EXPECTED, LOOK, VERDICT)


class ContextTests(unittest.TestCase):
    def test_context_has_step_expected_observation_and_verdict(self):
        self.assertEqual(CTX["step"], {"id": 2, "instruction": "Blue wire into terminal 4.", "place": {"T4": "blue wire"}})
        self.assertEqual(CTX["expected"], EXPECTED)
        self.assertEqual(CTX["observed"], {"camera": {"T2": "red wire", "T3": "blue wire"},
                                           "colour_check": {"T2": "red wire", "T3": "blue wire"}})
        self.assertEqual(CTX["verdict"]["state"], "FAIL")
        self.assertEqual(CTX["verdict"]["missing"], ["T4"])

    def test_no_look_yet(self):
        ctx = build_context(STEP, EXPECTED, None, None)
        self.assertIsNone(ctx["observed"])
        self.assertIsNone(ctx["verdict"])


class GuardTests(unittest.TestCase):
    def test_known_terminals_and_parts_stay(self):
        text = "Terminal 3 has the blue wire, but it belongs in terminal 4."
        self.assertEqual(guard(text, CTX), text)

    def test_every_block_terminal_is_nameable(self):
        # Builder, Oct 29: T1-T8 (config/terminal_block.json) can always be named; the model reads them off the crop.
        self.assertEqual(guard("The terminal block is green from terminal 1 to terminal 8.", CTX),
                         "The terminal block is green from terminal 1 to terminal 8.")
        self.assertEqual(guard("T5 is empty.", CTX), "T5 is empty.")
        self.assertEqual(guard("Move it to terminal 6.", CTX), "Move it to terminal 6.")

    def test_a_terminal_the_block_does_not_have_drops_the_sentence(self):
        self.assertEqual(guard("Move it to terminal 9.", CTX), NOT_SURE)
        self.assertEqual(guard("The block is green. Move it to terminal 9.", CTX), "The block is green.")

    def test_an_unknown_part_drops_the_sentence_whole(self):
        self.assertEqual(guard("That is a green wire next to a diode.", CTX), NOT_SURE)
        self.assertEqual(guard("Terminal 2 has the red wire. There is a diode in terminal 5.", CTX),
                         "Terminal 2 has the red wire.")

    def test_contents_claims_must_match_the_json(self):
        # Nameable is not the same as true: what a terminal holds must come from observed/expected/plan/verdict.
        self.assertEqual(guard("Terminal 5 has the red wire.", CTX), NOT_SURE)
        self.assertEqual(guard("The terminal block is green. Terminal 6 has the blue wire.", CTX),
                         "The terminal block is green.")
        self.assertEqual(guard("Terminal 2 has the blue wire.", CTX), NOT_SURE)          # T2 holds red

    def test_the_mornings_answers_pass_unchanged(self):
        for text in ("Terminal 2 has red wire. The check failed because the blue wire is in terminal 3 instead "
                     "of terminal 4.",
                     "The step is not done because terminal 4 is missing the blue wire. The blue wire is in "
                     "terminal 3 instead, with terminal 2 correctly holding the red wire."):
            self.assertEqual(guard(text, CTX), text)

    def test_at_most_two_sentences(self):
        self.assertEqual(guard("Terminal 2 has the red wire. Terminal 3 has the blue wire. Terminal 4 is empty.", CTX),
                         "Terminal 2 has the red wire. Terminal 3 has the blue wire.")

    def test_terminal_block_and_colour_words_pass(self):
        for text in ("The terminal block is green.", "It is a green terminal block with eight screws.",
                     "The terminal block is green; terminal 2 has the red wire."):
            self.assertEqual(guard(text, CTX), text)

    def test_empty_is_not_sure(self):
        self.assertEqual(guard("   ", CTX), NOT_SURE)


class FakeAsk:
    def __init__(self, text="Terminal 2 has the red wire.", error=None):
        self.text, self.error, self.calls = text, error, []

    def __call__(self, messages, image=None, json_schema=None):
        self.calls.append({"messages": messages, "image": image, "json_schema": json_schema})
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


class AnswerTests(unittest.TestCase):
    def test_sends_rules_question_context_and_crop(self):
        ask, crop = FakeAsk(), np.zeros((10, 10, 3), np.uint8)
        self.assertEqual(answer("What's in terminal 2?", CTX, crop=crop, ask=ask), "Terminal 2 has the red wire.")
        msgs = ask.calls[0]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": SYSTEM})
        self.assertIn("What's in terminal 2?", msgs[1]["content"])
        self.assertEqual(json.loads(msgs[1]["content"].split("\n", 1)[1].split("\n", 1)[1]), CTX)
        self.assertIs(ask.calls[0]["image"], crop)

    def test_the_rules_say_who_decides(self):
        for rule in ("Answer only the question asked, in one or two sentences.", "terminal", "not sure",
                     "verdict"):
            self.assertIn(rule, SYSTEM)

    def test_json_wins_and_the_image_is_for_appearance(self):
        # Builder, Oct 29: the old "if the JSON doesn't answer, say not sure" blocked every image-only question.
        self.assertIn("Use the JSON for what is in each terminal and for the verdict; the JSON always wins. "
                      "Use the image for appearance and identity (colours, shapes, what an object is). "
                      "If neither answers, say: not sure.", SYSTEM)
        self.assertNotIn("If the JSON doesn't answer", SYSTEM)

    def test_the_answer_is_guarded(self):
        self.assertEqual(answer("q", CTX, ask=FakeAsk("It goes in terminal 9.")), NOT_SURE)
        self.assertEqual(answer("q", CTX, ask=FakeAsk("The block is green. It goes in terminal 9.")),
                         "The block is green.")

    def test_model_failure_or_no_budget_is_not_sure(self):
        self.assertEqual(answer("q", CTX, ask=FakeAsk(error=LocalModelError("HTTP 500"))), NOT_SURE)
        self.assertEqual(answer("q", CTX, ask=FakeAsk(error=BudgetExceeded("30 of 30"))), NOT_SURE)


STEP1 = Step(1, "Red wire into terminal 2.", {"T2": Placement("red wire")}, "visual")
FAIL1 = Verdict("FAIL", errors=[{"slot": "T2", "kind": "wrong_part", "expected": "red wire", "observed": "blue wire"}],
                reason="mistake seen by both", expected={"T2": "red wire"})
LOOK1 = Look(obs(T2="blue wire"), obs(T2="blue wire"))


class ExpectedVsObservedTests(unittest.TestCase):
    """P2-3: the plan ("expected") and what the witnesses saw ("observed") reach the model as separate keys."""

    def test_expected_and_observed_are_separate_and_never_merged(self):
        ctx = build_context(STEP, EXPECTED, Look(obs(), obs()), VERDICT)
        self.assertEqual(ctx["expected"], EXPECTED)
        self.assertEqual(ctx["observed"], {"camera": {}, "colour_check": {}})   # nothing planned leaks in
        self.assertNotIn("expected_after_step", ctx)
        sent = json.loads(messages_for("q", ctx)[1]["content"].split("\n", 2)[2])
        self.assertEqual(sent["expected"], EXPECTED)
        self.assertEqual(sent["observed"], {"camera": {}, "colour_check": {}})

    def test_an_occupancy_claim_needs_the_observation_not_the_plan(self):
        # T4 should get the blue wire (expected), but nobody saw it there: "has" is an occupancy claim.
        self.assertEqual(guard("Terminal 4 has the blue wire.", CTX), NOT_SURE)
        self.assertEqual(guard("Terminal 4 needs the blue wire.", CTX), "Terminal 4 needs the blue wire.")
        self.assertEqual(guard("Terminal 3 has the blue wire.", CTX), "Terminal 3 has the blue wire.")


class CompletionClaimTests(unittest.TestCase):
    """A sentence saying a step is done/passed/correct/complete/good to go survives only on a PASS verdict."""

    def ctx(self, verdict):
        return build_context(STEP1, {"T2": "red wire"}, LOOK1, verdict)

    def test_step_1_is_done_with_a_fail_verdict_is_not_sure(self):
        self.assertEqual(answer("q", self.ctx(FAIL1), ask=FakeAsk("Step 1 is done.")), NOT_SURE)

    def test_every_completion_word_is_dropped_unless_pass(self):
        for text in ("Step 1 is done.", "Step 1 passed.", "That step is correct.", "The step is complete.",
                     "You're good to go.", "It's finished.", "Step 1 is completed."):
            for v in (FAIL1, Verdict("UNKNOWN"), Verdict("VERIFYING"), Verdict("INCOMPLETE", missing=["T2"]), None):
                self.assertEqual(guard(text, self.ctx(v)), NOT_SURE, (text, v and v.state))

    def test_only_the_claim_is_dropped(self):
        self.assertEqual(guard("Step 1 is done. Terminal 2 has the blue wire.", self.ctx(FAIL1)),
                         "Terminal 2 has the blue wire.")

    def test_a_pass_verdict_keeps_the_claim(self):
        self.assertEqual(guard("Step 1 is done.", self.ctx(Verdict("PASS"))), "Step 1 is done.")

    def test_a_later_step_is_never_claimed_done(self):
        self.assertEqual(guard("Step 2 is done.", self.ctx(Verdict("PASS"))), NOT_SURE)

    def test_saying_it_is_not_done_stays(self):
        self.assertEqual(guard("Step 1 is not done yet.", self.ctx(FAIL1)), "Step 1 is not done yet.")
        self.assertEqual(guard("It isn't complete.", self.ctx(FAIL1)), "It isn't complete.")


if __name__ == "__main__":
    unittest.main()
