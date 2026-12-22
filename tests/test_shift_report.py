"""assemvio/shift_report.py: numbers from code, one model call for prose, guarded. Fake the model only."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from assemvio import shift_report as sr


def check(t, step, state, errors=(), missing=()):
    return {"t": t, "event": "check", "step": step, "state": state,
            "errors": [{"slot": s, "kind": k, "expected": e, "observed": o} for s, k, e, o in errors],
            "missing": list(missing)}


# Two builds of a 2-step plan. Build 1: step 1 takes 30 s with a wrong-hole mistake at T3 (checked twice, one
# mistake); step 2 takes 20 s. Build 2: step 1 takes 10 s; step 2 takes 40 s with a mistake at T3, then T4.
EVENTS = [
    {"t": 0, "event": "step_start", "step": 1},
    check(12, 1, "FAIL", [("T3", "unexpected", None, "red wire")], ["T2"]),
    check(15, 1, "FAIL", [("T3", "unexpected", None, "red wire")], ["T2"]),
    check(30, 1, "PASS"), {"t": 30, "event": "step_done", "step": 1},
    {"t": 30, "event": "step_start", "step": 2},
    check(50, 2, "PASS"), {"t": 50, "event": "step_done", "step": 2},
    {"t": 100, "event": "step_start", "step": 1},
    check(110, 1, "PASS"), {"t": 110, "event": "step_done", "step": 1},
    {"t": 110, "event": "step_start", "step": 2},
    check(120, 2, "FAIL", [("T3", "wrong_part", "blue wire", "red wire")]),
    check(130, 2, "FAIL", [("T4", "unexpected", None, "blue wire")]),
    check(150, 2, "PASS"), {"t": 150, "event": "step_done", "step": 2},
]


class FakeModel:
    def __init__(self, text=None, fail=False):
        self.calls, self.text, self.fail = [], text, fail

    def __call__(self, messages, **kw):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("no budget")
        return SimpleNamespace(text=self.text)


class StatsTests(unittest.TestCase):
    def test_numbers_come_from_the_events(self):
        s = sr.stats(EVENTS)
        self.assertEqual(s["steps_done"], 4)
        self.assertEqual(s["mistakes_caught"], 3)         # the repeated identical FAIL counts once
        self.assertEqual(s["time_per_step_s"], {1: 20.0, 2: 30.0})   # mean over builds
        self.assertEqual(s["most_missed_slot"], "T3")
        self.assertEqual(s["most_missed_count"], 2)
        self.assertEqual(s["total_time_s"], 150.0)

    def test_an_empty_log_has_no_most_missed_slot(self):
        s = sr.stats([])
        self.assertEqual((s["steps_done"], s["mistakes_caught"], s["most_missed_slot"]), (0, 0, None))

    def test_unsure_never_counts_as_a_pass(self):
        events = [{"t": 0, "event": "step_start", "step": 1}, check(5, 1, "UNSURE"), check(9, 1, "UNSURE")]
        s = sr.stats(events)
        self.assertEqual((s["steps_done"], s["passed_checks"], s["unsure_checks"]), (0, 0, 2))
        self.assertEqual(sr.stats(EVENTS)["passed_checks"], 4)
        self.assertIn("Unsure checks: 2", sr.shift_report(events, ask=FakeModel("")))

    def test_a_step_done_right_after_unsure_is_not_counted(self):
        events = [{"t": 0, "event": "step_start", "step": 1}, check(5, 1, "UNSURE"),
                  {"t": 6, "event": "step_done", "step": 1}]
        self.assertEqual(sr.stats(events)["steps_done"], 0)

    def test_events_load_from_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shift.jsonl"
            p.write_text("\n".join(json.dumps(e) for e in EVENTS) + "\n\n")
            self.assertEqual(sr.load_events(p), EVENTS)


class ReportTests(unittest.TestCase):
    def test_one_model_call_and_its_prose_is_kept_when_it_holds_up(self):
        model = FakeModel("A steady shift with 4 steps done. Terminal 3 drew 2 of the 3 mistakes, so show it again.")
        text = sr.shift_report(EVENTS, ask=model)
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Steps done: 4", text)
        self.assertIn("Most-missed slot: T3 (2 mistakes)", text)
        self.assertIn("A steady shift with 4 steps done.", text)
        self.assertIn("Terminal 3 drew 2 of the 3 mistakes", text)

    def test_a_sentence_with_an_invented_number_is_dropped(self):
        model = FakeModel("Errors fell 40 percent today. Most mistakes were at terminal 3.")
        text = sr.shift_report(EVENTS, ask=model)
        self.assertNotIn("40", text)
        self.assertIn("Most mistakes were at terminal 3.", text)

    def test_a_spelled_out_invented_number_is_dropped_too(self):
        model = FakeModel("Seven workers trained today. Most mistakes were at terminal 3.")
        text = sr.shift_report(EVENTS, ask=model)
        self.assertNotIn("Seven", text)

    def test_the_answer_guard_drops_a_part_in_a_terminal_nobody_saw(self):
        model = FakeModel("The diode in terminal 3 was the trouble. Most mistakes were at terminal 3.")
        text = sr.shift_report(EVENTS, ask=model)
        self.assertNotIn("diode", text)

    def test_model_failing_leaves_the_numbers(self):
        text = sr.shift_report(EVENTS, ask=FakeModel(fail=True))
        self.assertIn("Steps done: 4", text)
        self.assertNotIn("not sure", text)

    def test_the_report_is_at_most_30_lines_even_for_a_long_plan(self):
        events = []
        for k in range(1, 61):
            events += [{"t": k * 10, "event": "step_start", "step": k},
                       {"t": k * 10 + 5, "event": "step_done", "step": k}]
        text = sr.shift_report(events, ask=FakeModel("A long shift."))
        self.assertLessEqual(len(text.splitlines()), 30)
        self.assertIn("A long shift.", text)


if __name__ == "__main__":
    unittest.main()
