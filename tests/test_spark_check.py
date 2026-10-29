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


if __name__ == "__main__":
    unittest.main()
