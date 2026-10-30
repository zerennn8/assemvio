"""scripts/voice_bench.py: end-of-speech -> intent latency over a real mic. Here only the bookkeeping is
tested, with a fake listener: no mic, no API."""
import io
import os
import threading
import unittest
from contextlib import redirect_stdout
from unittest import mock

from assemvio.voice.intents import Intent, Kind
from scripts import voice_bench


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation_like_numpy(self):
        values = [100, 200, 300, 400, 500]
        self.assertEqual(voice_bench.percentile(values, 50), 300)
        self.assertEqual(voice_bench.percentile(values, 95), 480)
        self.assertEqual(voice_bench.percentile([7], 95), 7)
        self.assertEqual(voice_bench.percentile([1000, 2000], 50), 1500)

    def test_empty_is_none(self):
        self.assertIsNone(voice_bench.percentile([], 50))


class LineTests(unittest.TestCase):
    def test_one_line_per_utterance(self):
        line = voice_bench.format_row(3, 812.4, Intent(Kind.CHECK), "Check it.", Kind.CHECK)
        self.assertEqual(line, "  3    812 ms  CHECK     'Check it.'  (said: CHECK)")

    def test_mismatch_is_marked(self):
        line = voice_bench.format_row(1, 95.0, Intent(Kind.NONE), "deck", Kind.CHECK)
        self.assertTrue(line.endswith("(said: CHECK)  MISHEARD"))


class FakeListener:
    """Fires scripted (intent, transcript, latency_s) on start, from its own thread like the real one."""

    def __init__(self, on_intent, script, clock, status="running"):
        self.on_intent, self.script, self.clock, self.status = on_intent, script, clock, status
        self.sessions, self.stopped = 1, False

    def start(self):
        def run():
            for intent, text, latency in self.script:
                self.on_intent(intent, text, self.clock() - latency)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    @property
    def running(self):
        return self.status == "running"

    def stop(self):
        self.stopped = True
        self.status = "stopped"


class MainTests(unittest.TestCase):
    def run_main(self, script, argv, status="running"):
        made = []

        def make(on_intent):
            made.append(FakeListener(on_intent, script, lambda: 50.0, status))
            return made[-1]

        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(voice_bench.time, "monotonic", lambda: 50.0):
            code = voice_bench.main(argv, make_listener=make)
        return code, out.getvalue(), made[0]

    def test_reports_p50_p95_and_the_target(self):
        script = [(Intent(Kind.CHECK), "check", 0.8), (Intent(Kind.REPEAT), "repeat", 1.2),
                  (Intent(Kind.CONFIRM), "confirm", 2.0)]
        code, out, lst = self.run_main(script, ["--count", "3"])
        self.assertEqual(code, 0)
        self.assertIn("  1    800 ms  CHECK", out)
        self.assertIn("n=3  p50 1200 ms  p95 1920 ms  max 2000 ms", out)
        self.assertIn("target p50 < 1500 ms: OK", out)
        self.assertIn("heard right: 3/3", out)
        self.assertTrue(lst.stopped)

    def test_over_target_is_said(self):
        script = [(Intent(Kind.CHECK), "check", 1.6), (Intent(Kind.CHECK), "check", 1.7)]
        code, out, _ = self.run_main(script, ["--count", "2"])
        self.assertIn("target p50 < 1500 ms: OVER", out)

    def test_listener_that_cannot_start_exits_1(self):
        code, out, _ = self.run_main([], ["--count", "3"], status="budget")
        self.assertEqual(code, 1)
        self.assertIn("listener stopped: budget", out)

    def test_max_calls_sets_the_voice_cap_before_config_loads(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASSEMVIO_VOICE_MAX", None)
            voice_bench.parse(["--max-calls", "2"])
            self.assertEqual(os.environ["ASSEMVIO_VOICE_MAX"], "2")

    def test_prompts_cycle_through_every_intent(self):
        kinds = [k for _, k in voice_bench.PROMPTS]
        self.assertEqual(set(kinds), set(Kind) - {Kind.NONE})


if __name__ == "__main__":
    unittest.main()
