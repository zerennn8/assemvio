"""assemvio/redact.py: secrets never reach a log line or a printed exception."""
import io
import logging
import re
import unittest
from pathlib import Path
from unittest import mock

from assemvio import redact as R

FAKE_KEY = "sk-fake-abcdef0123456789"
ROOT = Path(__file__).resolve().parent.parent


class RedactTests(unittest.TestCase):
    def test_the_api_key_value_is_masked(self):
        with mock.patch.dict("os.environ", {"META_API_KEY": FAKE_KEY}):
            self.assertEqual(R.redact(f"HTTP 401 for {FAKE_KEY}!"), "HTTP 401 for ***!")

    def test_bearer_tokens_are_masked(self):
        self.assertEqual(R.redact("Authorization: Bearer abc.DEF-123_x=="), "Authorization: Bearer ***")

    def test_key_token_secret_assignments_are_masked(self):
        for text, want in [("api_key=abc123 next", "api_key=*** next"),
                           ("ACCESS_TOKEN: 'zz9'", "ACCESS_TOKEN: '***'"),
                           ('{"client_secret": "s3"}', '{"client_secret": "***"}'),
                           ("url?a=1&token=t0k&b=2", "url?a=1&token=***&b=2")]:
            with self.subTest(text=text):
                self.assertEqual(R.redact(text), want)

    def test_plain_text_is_left_alone(self):
        self.assertEqual(R.redact("step 3: red wire into T1 (score=0.91)"), "step 3: red wire into T1 (score=0.91)")

    def test_a_logged_exception_shows_stars_not_the_key(self):
        log = logging.getLogger("assemvio.test_redact")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        log.addHandler(handler)
        self.addCleanup(log.removeHandler, handler)
        R.install(log)
        with mock.patch.dict("os.environ", {"META_API_KEY": FAKE_KEY}):
            try:
                raise RuntimeError(f"request failed with key {FAKE_KEY}")
            except RuntimeError:
                log.exception("upload %s", f"Bearer {FAKE_KEY}")
        out = stream.getvalue()
        self.assertNotIn(FAKE_KEY, out)
        self.assertIn("upload Bearer ***", out)
        self.assertIn("RuntimeError: request failed with key ***", out)

    def test_install_covers_every_root_handler_once(self):
        import sys
        self.addCleanup(setattr, sys, "excepthook", sys.excepthook)
        root = logging.getLogger()
        handler = logging.StreamHandler(io.StringIO())
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        R.install()
        R.install()
        self.assertEqual(sum(isinstance(f, R.RedactFilter) for f in handler.filters), 1)

    def test_scripts_redact_every_exception_they_print(self):
        for path in sorted((ROOT / "scripts").glob("*.py")):
            src = path.read_text(encoding="utf-8")
            for name in set(re.findall(r"except\b[^\n]*\bas (\w+):", src)):
                for line in re.findall(rf"print\(.*\{{{name}\b.*", src):
                    with self.subTest(script=path.name, line=line.strip()):
                        self.assertIn("redact(", line)


if __name__ == "__main__":
    unittest.main()
