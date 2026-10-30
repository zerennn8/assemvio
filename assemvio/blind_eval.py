"""Blind-eval log and its summary (used by scripts/blind_eval.py).

Moved verbatim from scripts/ in the Assemvio rename; bodies unchanged."""
import csv
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import hardware


FIELDS = ("timestamp", "step", "placed", "truth", "verdict", "time_s")
VERDICTS = ("PASS", "FAIL", "UNKNOWN", "UNSURE", "VERIFYING", "INCOMPLETE")


class EvalLog:
    def __init__(self, path):
        self.path = Path(path)

    def log(self, step, placed, truth, verdict, time_s, timestamp=None):
        verdict = verdict.upper()
        if verdict not in VERDICTS:
            raise ValueError(f"verdict {verdict!r} is not one of {', '.join(VERDICTS)}")
        new = not self.path.exists() or self.path.stat().st_size == 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(FIELDS)
            w.writerow([timestamp or datetime.now().isoformat(timespec="seconds"), int(step), placed.strip(),
                        truth.strip(), verdict, float(time_s)])


def read_log(path):
    with open(path, newline="") as f:
        return [dict(r, step=int(r["step"]), time_s=float(r["time_s"])) for r in csv.DictReader(f)]


def _rate(num, den):
    return num / den if den else None


def summarize(rows):
    mistakes = [r for r in rows if r["placed"] != r["truth"]]
    correct = [r for r in rows if r["placed"] == r["truth"]]
    caught = sum(r["verdict"] == "FAIL" for r in mistakes)
    false_alarms = sum(r["verdict"] == "FAIL" for r in correct)
    r_j, a_j = _rate(caught, len(mistakes)), _rate(false_alarms, len(correct))
    if r_j is None or a_j is None or (a_j == 0 and r_j == 0):
        ratio = None    # nothing to divide: no mistakes, no correct placements, or 0/0
    elif a_j == 0:
        ratio = math.inf   # caught some with no false alarm: the ratio has no finite value at this N
    else:
        ratio = r_j / a_j
    return {"placements": len(rows), "real_mistakes": len(mistakes), "correct": len(correct),
            "caught": caught, "missed": sum(r["verdict"] == "PASS" for r in mistakes), "false_alarms": false_alarms,
            "unknown_on_mistake": sum(r["verdict"] == "UNKNOWN" for r in mistakes),
            "unknown_on_correct": sum(r["verdict"] == "UNKNOWN" for r in correct),
            # UNSURE is never a pass: not "missed" on a mistake, not "passed" on a correct placement (P2-8)
            "unsure_on_mistake": sum(r["verdict"] == "UNSURE" for r in mistakes),
            "unsure_on_correct": sum(r["verdict"] == "UNSURE" for r in correct),
            "passed": sum(r["verdict"] == "PASS" for r in rows),
            "r_J": r_j, "a_J": a_j, "ratio": ratio, "total_time_s": sum(r["time_s"] for r in rows)}


def report(s):
    def frac(num, den, rate):
        return f"{num}/{den} = {rate:.3f}" if rate is not None else f"{num}/{den} = n/a"
    ratio = ("n/a" if s["ratio"] is None else "inf (no false alarms yet)" if math.isinf(s["ratio"])
             else f"{s['ratio']:.2f}")
    return "\n".join([
        f"placements {s['placements']}: real mistakes {s['real_mistakes']}, correct {s['correct']}",
        f"caught {s['caught']}, missed (PASS on a mistake) {s['missed']}, false alarms {s['false_alarms']}",
        f"UNKNOWN on a mistake {s['unknown_on_mistake']}, on a correct placement {s['unknown_on_correct']}",
        f"UNSURE on a mistake {s['unsure_on_mistake']}, on a correct placement {s['unsure_on_correct']}",
        f"r_J = {frac(s['caught'], s['real_mistakes'], s['r_J'])}",
        f"a_J = {frac(s['false_alarms'], s['correct'], s['a_J'])}",
        f"r_J/a_J = {ratio}",
        f"total time {s['total_time_s']:.1f} s",
        f"N = {s['placements']}: preliminary, not a measured rate."])


# ---------------------------------------------------------------- per-terminal scoring (P2-9)

OUTCOMES = ("correct", "missed", "wrong", "extra", "unsure")


def score_frame(observed, truth, unsure=()):
    """{terminal: outcome} for EVERY terminal in hardware.TERMINALS, in order. observed, truth: {slot: part},
    a slot left out is empty. Empty where truth is empty is "correct"; unsure terminals are "unsure", never
    correct. missed: truth has a part, nothing seen. wrong: both have one, different. extra: seen, truth empty."""
    out = {}
    for t in hardware.TERMINALS:
        want, got = truth.get(t), observed.get(t)
        out[t] = ("unsure" if t in unsure else "correct" if want == got else "missed" if got is None
                  else "extra" if want is None else "wrong")
    return out


def score_table(frames):
    """Counts of each outcome over {frame name: score_frame(...)}, plus "terminals" scored in all."""
    c = Counter({k: 0 for k in OUTCOMES})
    c.update(o for frame in frames.values() for o in frame.values())
    c["terminals"] = sum(len(f) for f in frames.values())
    return c


def format_score_table(frames):
    """One line per frame (its non-correct terminals), then the missed/wrong/extra/unsure totals."""
    lines = []
    for name, frame in frames.items():
        bad = ", ".join(f"{t} {o}" for t, o in frame.items() if o != "correct") or "all correct"
        lines.append(f"{name:<22} {bad}")
    c = score_table(frames)
    lines += ["", f"{'frames':<10}{len(frames):>6}", f"{'terminals':<10}{c['terminals']:>6}"]
    lines += [f"{k:<10}{c[k]:>6}" for k in OUTCOMES]
    lines.append(f"N = {len(frames)} frames: preliminary, not a measured rate.")
    return "\n".join(lines)


# ---------------------------------------------------------------- join to the events.py log (EV-3)

JOIN_TOL_S = 1.0


def _when(stamp):
    return datetime.fromisoformat(str(stamp))


def join_events(rows, events, tol_s=JOIN_TOL_S):
    """Join CSV rows (read_log) to verdict events (events.read_events) on step id + wall time: a row takes the
    nearest verdict on its step within tol_s seconds of its timestamp, each verdict used once. The row's
    verdict becomes the logged one; the human labels (placed, truth) stay. Returns (joined rows, unmatched)."""
    verdicts = [e for e in events if e["kind"] == "verdict"]
    used, joined, unmatched = set(), [], []
    for r in rows:
        t = _when(r["timestamp"])
        best = None
        for i, e in enumerate(verdicts):
            if i in used or str(e["step_id"]) != str(r["step"]):
                continue
            try:
                gap = abs((_when(e["t_wall"]) - t).total_seconds())
            except ValueError:
                continue
            if gap <= tol_s and (best is None or gap < best[0]):
                best = (gap, i)
        if best is None:
            unmatched.append(r)
            continue
        used.add(best[1])
        e = verdicts[best[1]]
        state = str(e["payload"].get("state", "")).upper()
        joined.append(dict(r, verdict=state, t_wall=e["t_wall"], session_id=e["session_id"]))
    return joined, unmatched
