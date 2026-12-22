"""scripts/llm_check.py: the live check of the local language model. Fakes only here."""
import unittest

from scripts import llm_check


class LlmCheckTests(unittest.TestCase):
    def test_the_questions_and_narration_are_the_overnight_ones(self):
        self.assertEqual(llm_check.QUESTIONS, ("what's in terminal 2?", "why isn't this step done?", "what is this?",
                                                 "What color is the terminal block?"))

    def test_the_block_colour_check_needs_the_colour_absent_from_the_json(self):
        self.assertTrue(llm_check.colour_absent({"observed": {"camera": {"T2": "red wire"}}}, "green"))
        self.assertFalse(llm_check.colour_absent({"note": "the GREEN block"}, "green"))
        self.assertEqual(llm_check.NARRATION, "First the red wire goes into terminal 2. Then blue into terminal 3.")

    def test_the_compiled_plan_is_compared_by_order_terminal_part_and_who_checks(self):
        demo = {"steps": [{"id": 1, "instruction": "a", "place": [{"slot": "T2", "part": "red wire"}],
                           "verification": "visual"}]}
        reworded = {"steps": [{**demo["steps"][0], "instruction": "b", "why": "power"}]}
        unchecked = {"steps": [{**demo["steps"][0], "place": [], "verification": "human"}]}
        self.assertTrue(llm_check.same_job(reworded, demo))
        self.assertFalse(llm_check.same_job(unchecked, demo))
        self.assertFalse(llm_check.same_job({"steps": demo["steps"] * 2}, demo))
        self.assertFalse(llm_check.same_job(None, demo))


class ColourABTests(unittest.TestCase):
    def test_same_request_with_then_without_the_image(self):
        from types import SimpleNamespace
        calls = []

        def ask(messages, image=None, json_schema=None):
            calls.append((messages, image))
            return SimpleNamespace(text="The terminal block is green." if image is not None else "not sure",
                                   prompt_tokens=600 if image is not None else 300)

        crop = object()
        rows = llm_check.colour_ab({"step": {"place": {}}, "expected": {}, "observed": None,
                                      "verdict": None}, crop, ask)
        self.assertEqual([r["label"] for r in rows], ["with image", "without image"])
        self.assertIs(calls[0][1], crop)
        self.assertIsNone(calls[1][1])
        self.assertEqual(calls[0][0], calls[1][0])            # only the image differs
        self.assertEqual([r["spoken"] for r in rows], ["The terminal block is green.", "not sure"])
        self.assertEqual([r["prompt_tokens"] for r in rows], [600, 300])

    def test_ab_flag(self):
        self.assertTrue(llm_check.parse(["--colour-ab"]).colour_ab)
        self.assertFalse(llm_check.parse([]).colour_ab)


if __name__ == "__main__":
    unittest.main()
