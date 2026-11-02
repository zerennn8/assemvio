"""assemvio.voice.intents.parse: the fixed keyword grammar. No LLM, no network.

    python -m unittest tests.test_intents -v
"""
import unittest

from assemvio.voice.intents import Intent, Kind, parse

CHECK, REPEAT, CONFIRM, LEARN, QUESTION, NONE = (
    Kind.CHECK, Kind.REPEAT, Kind.CONFIRM, Kind.LEARN, Kind.QUESTION, Kind.NONE)

# (transcript, expected kind, expected text). Text is "" for every kind but LEARN and QUESTION.
CASES = [
    # CHECK: "check", "done", "check it"
    ("check", CHECK, ""),
    ("Check.", CHECK, ""),
    ("CHECK!", CHECK, ""),
    ("done", CHECK, ""),
    ("Done.", CHECK, ""),
    ("check it", CHECK, ""),
    ("Check it.", CHECK, ""),
    ("  check,   it  ", CHECK, ""),
    ("Check-it", CHECK, ""),
    # REPEAT: "repeat", "say that again"
    ("repeat", REPEAT, ""),
    ("Repeat.", REPEAT, ""),
    ("Say that again.", REPEAT, ""),
    ("say that, again!", REPEAT, ""),
    # CONFIRM: "confirm", "confirmed"
    ("confirm", CONFIRM, ""),
    ("Confirmed.", CONFIRM, ""),
    ("CONFIRMED!", CONFIRM, ""),
    # LEARN(text): starts with "learn", the rest is the narration
    ("learn red wire into terminal one", LEARN, "red wire into terminal one"),
    ("Learn: red wire into T1.", LEARN, "red wire into T1."),
    ("LEARN, the diode goes band to the right", LEARN, "the diode goes band to the right"),
    ("learn what? the blue one", LEARN, "what? the blue one"),
    ("Learn.", LEARN, ""),
    # QUESTION(text): starts with what/why/how/where/which/is/does, or ends with "?"
    ("What is this?", QUESTION, "What is this?"),
    ("what do I do next", QUESTION, "what do I do next"),
    ("What's next?", QUESTION, "What's next?"),
    ("Why did it fail", QUESTION, "Why did it fail"),
    ("How do I strip the wire?", QUESTION, "How do I strip the wire?"),
    ("Where does the red one go", QUESTION, "Where does the red one go"),
    ("Which terminal", QUESTION, "Which terminal"),
    ("Is this right", QUESTION, "Is this right"),
    ("Does the band face left?", QUESTION, "Does the band face left?"),
    ("The red one?", QUESTION, "The red one?"),
    ("Terminal two ?", QUESTION, "Terminal two ?"),
    ("  where now?  ", QUESTION, "where now?"),
    # NONE: near-misses and everything else
    ("deck", NONE, ""),
    ("checkers", NONE, ""),
    ("checked", NONE, ""),
    ("check check", NONE, ""),
    ("check it out", NONE, ""),
    ("con firm", NONE, ""),
    ("confirmation", NONE, ""),
    ("re peat", NONE, ""),
    ("repeating", NONE, ""),
    ("say that", NONE, ""),
    ("say it again", NONE, ""),
    ("undone", NONE, ""),
    ("done deal", NONE, ""),
    ("learning the board", NONE, ""),
    ("learned it", NONE, ""),
    ("whatever", NONE, ""),
    ("island", NONE, ""),
    ("howdy", NONE, ""),
    ("I think it's in", NONE, ""),
    ("", NONE, ""),
    ("   ", NONE, ""),
    ("...", NONE, ""),
]


class TestParse(unittest.TestCase):
    def test_table(self):
        self.assertGreaterEqual(len(CASES), 30)
        for transcript, kind, text in CASES:
            with self.subTest(transcript=transcript):
                self.assertEqual(parse(transcript), Intent(kind, text))

    def test_commands_win_over_a_trailing_question_mark(self):
        # An exact command is a command even when the ASR adds "?" (a choice to revisit: see intents.py).
        self.assertEqual(parse("Done?").kind, CHECK)
        self.assertEqual(parse("Repeat?").kind, REPEAT)

    def test_learn_wins_over_question(self):
        self.assertEqual(parse("Learn: is it the blue one?"), Intent(LEARN, "is it the blue one?"))

    def test_curly_apostrophe_and_fullwidth_question_mark(self):
        self.assertEqual(parse("What’s next").kind, QUESTION)
        self.assertEqual(parse("the red one？").kind, QUESTION)

    def test_none_input_is_none(self):
        self.assertEqual(parse(None), Intent(NONE))   # type: ignore[arg-type]

    def test_kind_names_are_stable_strings(self):
        # The mentor and logs compare these as strings; renaming one is an interface change.
        self.assertEqual([k.value for k in Kind],
                         ["CHECK", "REPEAT", "CONFIRM", "DONE_TEACHING", "LEARN", "QUESTION", "NONE"])

    def test_intent_is_hashable_and_defaults_to_empty_text(self):
        self.assertEqual(Intent(CHECK), Intent(CHECK, ""))
        self.assertEqual(len({Intent(CHECK), Intent(CHECK, "")}), 1)


if __name__ == "__main__":
    unittest.main()
