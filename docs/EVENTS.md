# Event log

`assemvio/events.py` writes one JSON object per line (JSONL):

```json
{"t_wall": "2026-11-02T10:00:05.312", "t_monotonic": 812.4, "session_id": "3f2a9c01b7e4",
 "step_id": 2, "kind": "verdict", "payload": {"state": "FAIL", "errors": [{"slot": "T2", "kind": "missing"}]}}
```

- `kind`: `check | verdict | speak | learn | key | cancel | vote | override | heard`. Anything else is dropped with a warning.
- `payload` goes through `redact()`: values under key/token/secret/password/auth names, `Bearer ...`,
  `sk-...`, and runs of 32+ key-like characters become `[redacted]`.
- A write error logs a warning and is dropped. It never raises into the mentor.
- `log_event` is a no-op until `events.configure(path)` is called, so tests and tools that never
  configure it write nothing.

`override`: a lead settled a "not sure" (`right` true or false, `terminals`, what the `camera` said). It names no one;
the unit record does. A step passed this way logs no PASS verdict.

Readers: `assemvio.shift_report.event_stats(read_events(path))` gives verdict counts (PASS / FAIL / UNSURE),
time per step, and mistakes caught, per `session_id`. `scripts/blind_eval.py summary eval/nov2.csv --events
logs/events.jsonl` joins the human-labelled CSV to the log on step id and wall time.

## Hook lines (added in WU-1)

These lines are in. `scripts/mentor_demo.py` calls `events.start_session(ROOT / "logs")` instead of the
single file below, so each run writes `logs/<session_id>.jsonl`. The ask-cancel line sits in the demo loop
(`assemvio/vision/mentor_view.run`), where the Esc handler now lives.

`scripts/mentor_demo.py`, once at startup, before `mentor.start()`:

```python
from assemvio import events
events.configure(Path(__file__).resolve().parent.parent / "logs" / "events.jsonl")
```

`assemvio/mentor.py`, import at the top:

```python
from .events import log_event
```

`Mentor._out`, after `self.message = text`:

```python
        log_event("speak", self.step.id if hasattr(self, "k") else None, text=text)
```

`Mentor.key`, first line after `if self.done: return`:

```python
        log_event("key", self.step.id, key=ch)
```

`Mentor.frame`, right after `self.cue()`:

```python
        log_event("check", self.step.id, frame_id=stamp["frame_id"])
```

`Mentor.apply`, after the `log.info("step %d check: ...")` line:

```python
        log_event("verdict", self.step.id, state=v.state, reason=v.reason, errors=v.errors, missing=v.missing)
```

Learn mode, after a plan is accepted (`learn.py`), and the ANSWER-mode Esc handler (`mentor_demo.py`):

```python
log_event("learn", None, steps=len(plan.steps))
log_event("cancel", mentor.step.id, what="ask")
```

`logs/` is gitignored: it holds what workers did on a shift.
