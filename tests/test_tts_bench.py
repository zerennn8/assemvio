"""scripts/tts_bench.py: --model picks the voice file, --no-play times synthesis to the first chunk without a
sound device (first audio on real hardware also includes opening the output)."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from scripts import tts_bench


class NoPlayTests(unittest.TestCase):
    def test_null_play_marks_the_first_chunk_and_consumes_them_all(self):
        seen, firsts = [], []

        def chunks():
            for i in range(3):
                seen.append(i)
                yield SimpleNamespace(sample_rate=22050, audio_int16_bytes=b"\0\0")

        tts_bench.null_play(chunks(), lambda: firsts.append(len(seen)))
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(firsts, [1])   # on_first ran once, as soon as the first chunk existed


class ArgsTests(unittest.TestCase):
    def test_model_and_no_play(self):
        args = tts_bench.parse(["--model", "voices/x.onnx", "--no-play", "--repeat", "2"])
        self.assertEqual(args.model, Path("voices/x.onnx"))
        self.assertTrue(args.no_play)
        self.assertEqual(args.repeat, 2)

    def test_missing_model_says_so(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = tts_bench.main(["--model", "voices/does-not-exist.onnx", "--no-play"])
        self.assertEqual(code, 0)
        self.assertIn(f"no Piper model at {Path('voices/does-not-exist.onnx')}", out.getvalue())

    def test_no_play_bench_reports_both_lines(self):
        class FakeVoice:
            def synthesize(self, text):
                yield SimpleNamespace(sample_rate=22050, audio_int16_bytes=b"\0\0" * len(text))

        out = io.StringIO()
        model = Path(__file__)   # any existing file: load is faked
        with redirect_stdout(out):
            tts_bench.main(["--model", str(model), "--no-play", "--repeat", "1"], load=lambda p: FakeVoice())
        text = out.getvalue()
        self.assertIn("piper   28 chars  first chunk", text)
        self.assertIn("piper   80 chars  first chunk", text)
        self.assertIn("(--no-play: synthesis only, no output device)", text)


if __name__ == "__main__":
    unittest.main()
