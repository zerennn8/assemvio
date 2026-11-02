# Architecture

How the mentor runs at the thread level: who owns which thread, what runs where, and what gets logged.
The verifier logic itself (belief tracker, states) is described in `CLAUDE.md` §4.

## Threads and lanes

Three threads in the live mentor (`scripts/mentor_demo.py`), plus the voice listener when voice is on.

| Thread | Created by | Runs | Never does |
|---|---|---|---|
| **Main (camera loop)** | the process | read frame, `ViewGate.assess`, `Mentor.frame`, `render()`, keys, `Worker.poll()` | wait on a model or on speech |
| **Perception lane** (`assemvio-worker`) | `jobs = Worker()` | SAM looks, Spark answers, learn look and learn compile | speak |
| **Speech lane** (`assemvio-speech`) | `speech = Worker(name="assemvio-speech")` | `speak()`: Piper or SAPI5, one utterance at a time | queue behind SAM |
| Voice listener | `assemvio/voice/listener.py` | Voice Transcribe websocket, intent parse, `on_intent` callback | block (it only calls `submit()`, which never blocks) |

Rules (`assemvio/jobs.py`):

- `submit()` returns at once (unbounded queue), so any thread may call it.
- Each job carries `job_id` (increasing), `kind`, `step_id`, `frame_id`, `t_monotonic` (submit time).
- `poll(current_step)` runs on the main thread once per frame and hands each finished job to its `on_done`
  only if it is the **newest job of its kind** and its `step_id` is the **current step**. Anything else is
  dropped and logged with the reason.
- Esc cancels the live jobs of a kind; a cancelled job that never started never runs, and a running one's
  result is discarded.
- Each lane times every job under its kind, plus `<kind>_wait` (submit to start). Numbers: [PERF.md](PERF.md).

```mermaid
sequenceDiagram
    participant M as Main (camera loop)
    participant P as Perception lane
    participant S as Speech lane
    M->>M: ViewGate.assess(frame): still, markers, no hand
    M->>P: submit("sam", perceive(frame), step_id, frame_id)
    M->>M: keeps rendering at camera rate
    P-->>M: job done
    M->>M: poll(): newest "sam" for current step? apply -> verdict
    M->>S: submit("speak", words)
    S-->>S: says it; lines arriving meanwhile coalesce
```

## Job kinds

| Kind | Lane | Submitted from | Does | Paid |
|---|---|---|---|---|
| `sam` | perception | `Mentor.frame` (`assemvio/mentor.py`) | SAM 3.1 look on a gated frame, then observe + cross-check | yes (budgeted, cached) |
| `spark` | perception | `Mentor.ask` | Spark answers the worker's question about the last look; never changes the verdict | yes (budgeted, cached) |
| `learn_look` | perception | `L` key (`assemvio/vision/mentor_view.py`) | `Learner.start`: look at the expert's finished board, SAM vs colour, ask about UNSURE terminals | yes |
| `learn_compile` | perception | Enter after narration | `Learner.finish`: compile narration (Spark or Glimmer), validate, merge with the look; camera-only plan if compile fails | Spark: yes. Glimmer: no |
| `speak` | speech | `Mentor._out` | Say one utterance | no (local TTS) |

Speech specifics (P4b-3): lines queued but not yet started are taken with `take_queued("speak")` and folded
into the next utterance, so a status line is never dropped. Only a queued instruction for an older step is
replaced. A line identical to the one being said is skipped. The mic is zeroed while the speech lane talks.

Without a speech worker, `speak` shares the perception lane (the P4 single-lane layout).

## Event log

`assemvio/events.py`: one redacted JSON object per line (JSONL). Full format and the exact call sites:
[EVENTS.md](EVENTS.md).

```json
{"t_wall": "2026-11-02T10:00:05.312", "t_monotonic": 812.4, "session_id": "3f2a9c01b7e4",
 "step_id": 2, "kind": "verdict", "payload": {"state": "FAIL", "errors": [{"slot": "T2", "kind": "missing"}]}}
```

| Event kind | Meaning |
|---|---|
| `check` | a frame went to a SAM look |
| `verdict` | the verifier's state for the step, reason, errors, missing |
| `speak` | a line handed to the speech lane |
| `learn` | a learned plan was accepted (step count) |
| `key` | a key or voice command |
| `cancel` | Esc cancelled a job |

- Any other kind is dropped with a warning. A write error warns and is dropped; it never raises into the mentor.
- Values under key/token/secret/password/auth names, `Bearer ...`, `sk-...` and long key-like runs become
  `[redacted]`.
- `log_event` is a no-op until `events.configure(path)` is called. **Status:** the logger and its readers are
  built and tested; the `log_event` calls in `mentor.py` / `mentor_demo.py` are listed in EVENTS.md but not
  added yet.
- Readers: `shift_report.event_stats` (PASS / FAIL / UNSURE counts, time per step, mistakes caught, per
  session; UNKNOWN counts as UNSURE) and `scripts/blind_eval.py summary ... --events logs/events.jsonl` (joins
  the human-labelled CSV on step id + wall time).
- `logs/` is gitignored.
