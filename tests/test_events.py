"""Event log (EV-1..4): writer, redaction, one-line helper, and the JSONL readers in shift_report / blind_eval."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from assemvio import events
from assemvio.events import EventLog, log_event, read_events, redact


class Tmp(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.dir = Path(self._d.name)
        self.addCleanup(self._d.cleanup)
        self.addCleanup(events.configure, None)


class TestEventLog(Tmp):
    def test_one_object_per_line_with_the_fields(self):
        p = self.dir / "ev.jsonl"
        log = EventLog(p, session_id="s1")
        log.write("verdict", 2, state="PASS")
        log.write("speak", 2, text="Step 2 done.")
        lines = p.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        e = json.loads(lines[0])
        self.assertEqual(set(e), {"t_wall", "t_monotonic", "session_id", "step_id", "kind", "payload"})
        self.assertEqual((e["session_id"], e["step_id"], e["kind"], e["payload"]), ("s1", 2, "verdict", {"state": "PASS"}))
        self.assertIn("T", e["t_wall"])

    def test_write_error_warns_and_does_not_raise(self):
        p = self.dir / "ev.jsonl"
        p.mkdir()   # a directory where the file should be: open() fails
        with self.assertLogs("assemvio.events", "WARNING"):
            self.assertIsNone(EventLog(p).write("key", 1, key="n"))

    def test_unknown_kind_warns_and_is_dropped(self):
        p = self.dir / "ev.jsonl"
        with self.assertLogs("assemvio.events", "WARNING"):
            EventLog(p).write("dance", 1)
        self.assertFalse(p.exists())

    def test_payload_is_redacted(self):
        p = self.dir / "ev.jsonl"
        EventLog(p).write("check", 1, api_key="abc", nested={"Authorization": "Bearer xyz"},
                          note="token sk-ABCDEFGHIJKLMNOPQRSTUV here", ok="red wire")
        pay = json.loads(p.read_text())["payload"]
        self.assertEqual(pay["api_key"], events.REDACTED)
        self.assertEqual(pay["nested"]["Authorization"], events.REDACTED)
        self.assertNotIn("sk-ABCDEFGHIJKLMNOPQRSTUV", pay["note"])
        self.assertEqual(pay["ok"], "red wire")

    def test_redact_leaves_plain_data_alone(self):
        d = {"state": "FAIL", "errors": [{"slot": "T2", "kind": "missing"}], "p": 0.9}
        self.assertEqual(redact(d), d)


class TestLogEvent(Tmp):
    def test_no_op_until_configured(self):
        events.configure(None)
        log_event("key", 1, key="n")   # nothing to write to; must not raise

    def test_one_line_call_site(self):
        p = self.dir / "ev.jsonl"
        events.configure(p, session_id="s9")
        log_event("cancel", 3, reason="esc")
        e = json.loads(p.read_text())
        self.assertEqual((e["session_id"], e["kind"], e["step_id"], e["payload"]), ("s9", "cancel", 3, {"reason": "esc"}))


def _ev(session, step, kind, t, t_wall="2026-11-02T10:00:00", **payload):
    return {"t_wall": t_wall, "t_monotonic": t, "session_id": session, "step_id": step, "kind": kind, "payload": payload}


class TestReaders(Tmp):
    def _file(self, rows):
        p = self.dir / "ev.jsonl"
        p.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
        return p

    def test_corrupt_line_is_skipped_with_a_warning(self):
        p = self._file([_ev("a", 1, "verdict", 1.0, state="PASS"), '{"t_wall": "2026', "[1, 2]",
                        _ev("a", 2, "verdict", 2.0, state="FAIL", errors=[{"slot": "T2"}])])
        with self.assertLogs("assemvio.events", "WARNING") as cm:
            evs = read_events(p)
        self.assertEqual(len(evs), 2)
        self.assertEqual(len(cm.records), 2)
        self.assertIn(":2", cm.output[0])   # names the line


if __name__ == "__main__":
    unittest.main()
