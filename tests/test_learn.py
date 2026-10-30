"""assemvio/learn.py: key L, one look + typed narration -> config/plan_learned.json. Fakes only: no camera, no API."""
import unittest

from assemvio.crosscheck import Look
from assemvio.learn import LEARN_PROMPTS, observed_map, unsure_message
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


if __name__ == "__main__":
    unittest.main()
