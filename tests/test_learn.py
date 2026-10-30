"""assemvio/learn.py: key L, one look + typed narration -> config/plan_learned.json. Fakes only: no camera, no API."""
import unittest

from assemvio.crosscheck import Look
from assemvio.learn import LEARN_PROMPTS, merge, observed_map, unsure_message
from assemvio.observe import Observation, Seen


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

    def test_sam_uncoloured_wire_takes_the_colour_witness_colour(self):
        m, unsure = observed_map(look({"T5": "wire"}, colour={"T5": "yellow wire"}))
        self.assertEqual((m, unsure), ({"T5": "yellow wire"}, []))

    def test_low_score_disagreement_occlusion_and_no_colour_are_unsure(self):
        self.assertEqual(observed_map(look({"T2": "red wire"}, scores={"T2": 0.2}))[1], ["T2"])
        self.assertEqual(observed_map(look({"T3": "red wire"}, colour={"T3": "blue wire"}))[1], ["T3"])
        self.assertEqual(observed_map(look({}, colour={"T4": "red wire"}))[1], ["T4"])   # colour-only wire
        self.assertEqual(observed_map(look({"T1": "red wire"}, occluded={"T6"}))[1], ["T6"])
        self.assertEqual(observed_map(look({"T5": "wire"}, colour={}))[1], ["T5"])        # no colour at all

    def test_unsure_message_names_the_first_terminal(self):
        self.assertEqual(unsure_message(["T3", "T5"]), "Not sure about terminal 3. Fix it and press L again.")


def step(slot, part, why="", verification="visual"):
    place = [{"slot": slot, "part": part}] if slot else []
    return {"id": 0, "instruction": "", "place": place, "verification": verification, "why": why}


class MergeTests(unittest.TestCase):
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
        self.assertEqual(warnings, ["You said blue wire in T3, I saw red wire. Using red wire."])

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
        self.assertEqual(warnings, ["You didn't mention the blue wire in T1. Added it as step 2.",
                                    "You didn't mention the yellow wire in T6. Added it as step 3."])

    def test_a_narrated_wire_not_seen_is_left_out_and_human_steps_stay(self):
        compiled = {"steps": [step("T2", "red wire"), step(None, None, "So it can't pull out.", "human")]}
        compiled["steps"][1]["instruction"] = "Tighten both screws."
        plan, warnings = merge({}, compiled)
        self.assertEqual(plan["steps"], [{"id": 1, "instruction": "Tighten both screws.", "place": [],
                                          "verification": "human", "why": "So it can't pull out."}])
        self.assertEqual(warnings, ["You said red wire in T2, I didn't see it. Leaving it out."])


if __name__ == "__main__":
    unittest.main()
