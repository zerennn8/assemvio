"""End-of-shift summary from the event log: code computes every number, one language-model call writes prose.

Event log: JSONL, one event per line, t in seconds (the mentor doesn't write this yet; wiring is next):
    {"t": 0,  "event": "step_start", "step": 1}
    {"t": 12, "event": "check", "step": 1, "state": "FAIL", "errors": [Verdict.errors...], "missing": ["T2"]}
    {"t": 30, "event": "step_done", "step": 1}

Numbers (all here, none from the model): steps done; mistakes caught (FAIL checks, a FAIL repeating the same
errors on the same step counted once); mean time per step id, start to done; most-missed slot (the slot named
most often in caught mistakes); total time. The model gets them as JSON and may add at most two sentences. Its text
goes through two guards: any sentence with a number (digits or a spelled-out one to twenty) that isn't in the
stats is dropped, then answer.guard drops terminal/part claims the log doesn't support. A failed call leaves
the numbers alone. The whole report is at most MAX_LINES lines.
"""
import json
import logging
import re
from collections import Counter, defaultdict

from .answer import NOT_SURE, guard

log = logging.getLogger("assemvio.shift_report")

MAX_LINES = 30
SYSTEM = ("You write a short end-of-shift note for a supervisor of new workers wiring terminal blocks. "
          "Write at most two sentences around the numbers in the JSON. Use only numbers that appear in the JSON; "
          "never compute, round, estimate or invent a number. Name terminals as 'terminal N'.")
WORD_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?|\b(?:" + "|".join(WORD_NUMBERS) + r")\b", re.IGNORECASE)


def load_events(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _mistakes(events):
    """Caught mistakes: (step, error) for each FAIL check, a FAIL repeating the step's last errors counted once."""
    out, last = [], {}
    for e in events:
        if e["event"] == "step_start":
            last.pop(e["step"], None)
        elif e["event"] == "check":
            key = json.dumps(e.get("errors", []), sort_keys=True) if e["state"] == "FAIL" else None
            if key is not None and key != last.get(e["step"]):
                out.append(e)
            last[e["step"]] = key
    return out


def _counted_done(events):
    """step_done events that count: not one whose step's last check was UNSURE (UNSURE is never a pass)."""
    last, out = {}, []
    for e in events:
        if e["event"] == "step_start":
            last.pop(e["step"], None)
        elif e["event"] == "check":
            last[e["step"]] = e["state"]
        elif e["event"] == "step_done" and last.get(e["step"]) != "UNSURE":
            out.append(e)
    return out


def stats(events):
    fails = _mistakes(events)
    done = _counted_done(events)
    started, times = {}, defaultdict(list)
    for e in events:
        if e["event"] == "step_start":
            started[e["step"]] = e["t"]
        elif e["event"] == "step_done" and e in done and e["step"] in started:
            times[e["step"]].append(e["t"] - started.pop(e["step"]))
    slots = Counter(err["slot"] for f in fails for err in f.get("errors", []))
    top = min(slots.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0])) if slots else (None, 0)
    ts = [e["t"] for e in events]
    checks = [e["state"] for e in events if e["event"] == "check"]
    return {"steps_done": len(done),
            "mistakes_caught": len(fails),
            "passed_checks": checks.count("PASS"),     # UNSURE is counted apart, never as a pass
            "unsure_checks": checks.count("UNSURE"),
            "time_per_step_s": {k: round(sum(v) / len(v), 1) for k, v in sorted(times.items())},
            "most_missed_slot": top[0], "most_missed_count": top[1],
            "total_time_s": round(max(ts) - min(ts), 1) if ts else 0.0,
            "_errors": [err for f in fails for err in f.get("errors", [])]}


def _numbers_lines(s):
    lines = [f"Steps done: {s['steps_done']}", f"Mistakes caught: {s['mistakes_caught']}",
             f"Total time: {s['total_time_s']:g} s"]
    if s["unsure_checks"]:
        lines.append(f"Unsure checks: {s['unsure_checks']}")
    if s["most_missed_slot"]:
        lines.append(f"Most-missed slot: {s['most_missed_slot']} ({s['most_missed_count']} mistakes)")
    per = [f"  step {k}: {v:g} s" for k, v in s["time_per_step_s"].items()]
    room = MAX_LINES - len(lines) - 5   # title, blank, header, blank, two prose sentences
    if len(per) > room:
        per = per[:room - 1] + [f"  ... {len(per) - room + 1} more steps"]
    return lines + (["Mean time per step:"] + per if per else [])


def _allowed_numbers(s):
    nums = {s["steps_done"], s["mistakes_caught"], s["total_time_s"], s["most_missed_count"], s["unsure_checks"]}
    nums |= set(s["time_per_step_s"]) | set(s["time_per_step_s"].values())
    nums |= {int(e["slot"][1:]) for e in s["_errors"] if e["slot"][1:].isdigit()}
    return {float(n) for n in nums}


def _number_guard(text, allowed):
    def ok(sentence):
        for m in NUMBER_RE.finditer(sentence):
            w = m.group(0).lower()
            if float(WORD_NUMBERS.get(w, w)) not in allowed:
                return False
        return True
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s and ok(s))


def _guard_context(s):
    """answer.guard's context shape: the caught mistakes are the only terminal/part pairs prose may claim."""
    return {"step": {"place": {}}, "expected": {}, "observed": None,
            "verdict": {"errors": s["_errors"], "missing": []}}


def prose(s, ask):
    public = {k: v for k, v in s.items() if not k.startswith("_")}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Shift numbers (JSON):\n{json.dumps(public)}"}]
    try:
        text = ask(messages).text
    except Exception as e:   # budget, HTTP: the numbers stand alone
        log.info("shift prose failed: %s: %s", type(e).__name__, e)
        return ""
    kept = _number_guard(text, _allowed_numbers(s))
    kept = guard(kept, _guard_context(s)) if kept else ""
    if kept != text.strip():
        log.info("shift prose guarded: %r -> %r", text, kept)
    return "" if kept == NOT_SURE else kept


def shift_report(events, ask=None):
    """The report text. ask: local_llm.ask (one call) or a fake."""
    if ask is None:
        from .local_llm import ask
    s = stats(events)
    lines = ["Shift report", ""] + _numbers_lines(s)
    words = prose(s, ask)
    if words:
        lines += ["", words]
    return "\n".join(lines[:MAX_LINES])


# ---------------------------------------------------------------- the events.py log (EV-3)

VERDICT_COUNTS = ("PASS", "FAIL", "UNSURE")


def _session_stats(evs):
    """Numbers for one session's events: code only, no model. UNKNOWN counts as UNSURE (neither is a pass);
    VERIFYING and INCOMPLETE are in-progress states, not counted. Time per step: first event on the step id to
    its last verdict, in t_monotonic seconds. A FAIL repeating the step's previous verdict's errors is one
    mistake, as in _mistakes."""
    counts = dict.fromkeys(VERDICT_COUNTS, 0)
    first, last_verdict, prev, caught = {}, {}, {}, 0
    for e in evs:
        step = e["step_id"]
        if step is None:
            continue
        first.setdefault(step, e["t_monotonic"])
        if e["kind"] != "verdict":
            continue
        last_verdict[step] = e["t_monotonic"]
        state = str(e["payload"].get("state", "")).upper()
        state = "UNSURE" if state == "UNKNOWN" else state
        if state in counts:
            counts[state] += 1
        key = json.dumps(e["payload"].get("errors", []), sort_keys=True) if state == "FAIL" else None
        if key is not None and key != prev.get(step):
            caught += 1
        prev[step] = key
    return {"verdicts": counts,
            "time_per_step_s": {k: round(last_verdict[k] - first[k], 1) for k in sorted(last_verdict, key=str)},
            "mistakes_caught": caught}


def event_stats(events, session_id=None):
    """{session_id: numbers} for events from events.read_events, one session never mixed into another; or,
    with session_id, that session's numbers (zeros if it has no events)."""
    if session_id is not None:
        return _session_stats([e for e in events if e["session_id"] == session_id])
    sessions = {}
    for e in events:
        sessions.setdefault(e["session_id"], []).append(e)
    return {sid: _session_stats(evs) for sid, evs in sessions.items()}


def format_event_stats(per_session):
    lines = []
    for sid, s in per_session.items():
        v = s["verdicts"]
        lines.append(f"session {sid}: PASS {v['PASS']}, FAIL {v['FAIL']}, UNSURE {v['UNSURE']}, "
                     f"mistakes caught {s['mistakes_caught']}")
        lines += [f"  step {k}: {t:g} s" for k, t in s["time_per_step_s"].items()]
    return "\n".join(lines) or "no events"


def main(argv=None):
    """python -m assemvio.shift_report logs/events.jsonl: the numbers per session, no model call."""
    import sys
    from .events import read_events
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m assemvio.shift_report EVENTS.jsonl")
        return 2
    print(format_event_stats(event_stats(read_events(args[0]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
