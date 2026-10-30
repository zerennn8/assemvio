"""shift_report / blind_eval read the event JSONL (EV-3, EV-4): synthetic files only."""
import json
import unittest

from assemvio.blind_eval import join_events
from assemvio.events import read_events
from assemvio.shift_report import event_stats
from tests.test_events import Tmp, _ev


class TestReaders(Tmp):
    def _file(self, rows):
        p = self.dir / "ev.jsonl"
        p.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
        return p

    def test_empty_file_gives_zero_counts(self):
        p = self._file([])
        self.assertEqual(read_events(p), [])
        self.assertEqual(event_stats([]), {})
        self.assertEqual(event_stats([], session_id="x"),
                         {"verdicts": {"PASS": 0, "FAIL": 0, "UNSURE": 0}, "time_per_step_s": {}, "mistakes_caught": 0})

    def test_two_sessions_stay_separate(self):
        evs = [_ev("a", 1, "speak", 10.0), _ev("b", 1, "speak", 500.0),
               _ev("a", 1, "verdict", 14.0, state="FAIL", errors=[{"slot": "T1"}]),
               _ev("b", 1, "verdict", 503.0, state="PASS"),
               _ev("a", 1, "verdict", 15.0, state="FAIL", errors=[{"slot": "T1"}]),   # same mistake again: once
               _ev("a", 1, "verdict", 20.0, state="PASS"),
               _ev("a", 2, "verdict", 22.0, state="UNKNOWN"),
               _ev("a", 2, "verdict", 25.0, state="PASS")]
        s = event_stats(evs)
        self.assertEqual(set(s), {"a", "b"})
        self.assertEqual(s["a"]["verdicts"], {"PASS": 2, "FAIL": 2, "UNSURE": 1})
        self.assertEqual(s["a"]["mistakes_caught"], 1)
        self.assertEqual(s["a"]["time_per_step_s"], {1: 10.0, 2: 3.0})
        self.assertEqual(s["b"], {"verdicts": {"PASS": 1, "FAIL": 0, "UNSURE": 0},
                                  "time_per_step_s": {1: 3.0}, "mistakes_caught": 0})

    def test_blind_eval_joins_on_step_and_t_wall(self):
        evs = [_ev("a", 1, "verdict", 1.0, t_wall="2026-11-02T10:00:05.300", state="FAIL"),
               _ev("a", 2, "verdict", 9.0, t_wall="2026-11-02T10:00:05.400", state="PASS"),
               _ev("a", 2, "speak", 9.1, t_wall="2026-11-02T10:00:05.500")]
        rows = [{"timestamp": "2026-11-02T10:00:05", "step": 2, "placed": "x", "truth": "y", "verdict": "", "time_s": 1.0},
                {"timestamp": "2026-11-02T10:09:00", "step": 1, "placed": "x", "truth": "x", "verdict": "", "time_s": 1.0}]
        joined, unmatched = join_events(rows, evs)
        self.assertEqual([r["verdict"] for r in joined], ["PASS"])   # step 2's verdict, not step 1's
        self.assertEqual(len(unmatched), 1)   # 9 minutes off: no join


    def test_blind_eval_cli_takes_verdicts_from_the_log(self):
        import contextlib, io
        from scripts.blind_eval import main
        from assemvio.blind_eval import EvalLog
        csv_path = self.dir / "eval.csv"
        EvalLog(csv_path).log(1, "red wire@T3", "red wire@T2", "PASS", 4.0, timestamp="2026-11-02T10:00:05")
        ev = self.dir / "ev.jsonl"
        ev.write_text(json.dumps(_ev("a", 1, "verdict", 1.0, t_wall="2026-11-02T10:00:05.200", state="FAIL",
                                     errors=[{"slot": "T3"}])) + "\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["summary", str(csv_path), "--events", str(ev)])
        text = out.getvalue()
        self.assertIn("session a: PASS 0, FAIL 1, UNSURE 0, mistakes caught 1", text)
        self.assertIn("caught 1, missed (PASS on a mistake) 0", text)   # the log's FAIL, not the typed PASS


if __name__ == "__main__":
    unittest.main()
