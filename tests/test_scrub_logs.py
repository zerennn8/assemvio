"""scripts/scrub_logs.py rewrites ignored voice utterances in old logs/*.jsonl to "(N words)".

Moved from tests/test_voice_strict.py when voice input left the submission (Nov 4); the logs from before
still exist, so the scrubber stays."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


class ScrubLogsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def line(self, kind="key", **payload):
        return json.dumps({"t_wall": "2026-11-02T10:00:00.000", "t_monotonic": 1.0, "session_id": "s",
                           "step_id": 1, "kind": kind, "payload": payload})

    def test_ignored_text_becomes_a_word_count_and_everything_else_is_untouched(self):
        from scripts import scrub_logs
        old = [self.line(source="voice", text="my password is hunter two", intent="ignored"),
               self.line(source="voice", text="Czech.", intent="CHECK"),
               self.line(source="voice", text="red into two", intent="text"),
               self.line("speak", text="Red wire into terminal 2."),
               "this line is not json",
               self.line(source="voice", text="  one   two ", intent="ignored")]
        (self.dir / "a.jsonl").write_text(chr(10).join(old) + chr(10))
        (self.dir / "b.jsonl").write_text(self.line(source="voice", text="hello", intent="ignored") + chr(10))
        (self.dir / "notes.txt").write_text("hello")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(scrub_logs.main(["scrub_logs.py", str(self.dir)]), 0)
        self.assertIn("scrubbed 3", out.getvalue())
        lines = (self.dir / "a.jsonl").read_text().splitlines()
        texts = [json.loads(l)["payload"].get("text") if l.startswith("{") else l for l in lines]
        self.assertEqual(texts, ["(5 words)", "Czech.", "red into two", "Red wire into terminal 2.",
                                 "this line is not json", "(2 words)"])
        self.assertEqual(json.loads((self.dir / "b.jsonl").read_text())["payload"]["text"], "(1 words)")
        self.assertNotIn("hunter", (self.dir / "a.jsonl").read_text())
        self.assertEqual((self.dir / "notes.txt").read_text(), "hello")

    def test_a_second_run_scrubs_nothing(self):
        from scripts import scrub_logs
        (self.dir / "a.jsonl").write_text(self.line(source="voice", text="hi there", intent="ignored") + chr(10))
        with redirect_stdout(io.StringIO()):
            scrub_logs.main(["x", str(self.dir)])
        out = io.StringIO()
        with redirect_stdout(out):
            scrub_logs.main(["x", str(self.dir)])
        self.assertIn("scrubbed 0", out.getvalue())

    def test_a_missing_folder_is_exit_2(self):
        from scripts import scrub_logs
        with redirect_stdout(io.StringIO()):
            self.assertEqual(scrub_logs.main(["x", str(self.dir / "nope")]), 2)


if __name__ == "__main__":
    unittest.main()
