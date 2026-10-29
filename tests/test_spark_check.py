"""scripts/spark_check.py: the overnight Spark run (1 compile + 3 questions), rerunnable with a stated cap."""
import os
import unittest
from unittest import mock

from scripts import spark_check


class SparkCheckTests(unittest.TestCase):
    def test_sam_is_switched_off_before_anything_loads_env(self):
        with mock.patch.dict(os.environ, {"MAX_API_CALLS": "50"}):
            spark_check.sam_off()
            self.assertEqual(os.environ["MAX_API_CALLS"], "0")   # load_dotenv never overrides a set variable

    def test_a_cap_must_be_stated(self):
        with self.assertRaises(SystemExit):
            spark_check.parse([])
        self.assertEqual(spark_check.parse(["--max-calls", "8"]).max_calls, 8)

    def test_the_questions_and_narration_are_the_overnight_ones(self):
        self.assertEqual(spark_check.QUESTIONS, ("what's in terminal 2?", "why isn't this step done?", "what is this?",
                                                 "What color is the terminal block?"))

    def test_the_block_colour_check_needs_the_colour_absent_from_the_json(self):
        self.assertTrue(spark_check.colour_absent({"observed": {"camera": {"T2": "red wire"}}}, "green"))
        self.assertFalse(spark_check.colour_absent({"note": "the GREEN block"}, "green"))
        self.assertEqual(spark_check.NARRATION, "First the red wire goes into terminal 2. Then blue into terminal 3.")


class ColourABTests(unittest.TestCase):
    def test_same_request_with_then_without_the_image(self):
        from types import SimpleNamespace
        calls = []

        def ask(messages, image=None, json_schema=None):
            calls.append((messages, image))
            return SimpleNamespace(text="The terminal block is green." if image is not None else "not sure",
                                   usage={"prompt_tokens": 600 if image is not None else 300})

        crop = object()
        rows = spark_check.colour_ab({"step": {"place": {}}, "expected_after_step": {}, "observed": None,
                                      "verdict": None}, crop, ask)
        self.assertEqual([r["label"] for r in rows], ["with image", "without image"])
        self.assertIs(calls[0][1], crop)
        self.assertIsNone(calls[1][1])
        self.assertEqual(calls[0][0], calls[1][0])            # only the image differs
        self.assertEqual([r["spoken"] for r in rows], ["The terminal block is green.", "not sure"])
        self.assertEqual([r["prompt_tokens"] for r in rows], [600, 300])

    def test_ab_flag(self):
        self.assertTrue(spark_check.parse(["--max-calls", "11", "--colour-ab"]).colour_ab)
        self.assertFalse(spark_check.parse(["--max-calls", "11"]).colour_ab)


if __name__ == "__main__":
    unittest.main()
