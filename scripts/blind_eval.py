"""Blind evaluation log for the Nov 2 novice trial: one CSV row per placement, then a summary.

    python scripts/blind_eval.py log eval/nov2.csv --step 1 --placed "red wire@T3" --truth "red wire@T2" \
        --verdict FAIL --time 12.4
    python scripts/blind_eval.py summary eval/nov2.csv

placed: what the novice actually put in (observer writes it). truth: what the plan wanted there. verdict: what
Knowforge said (PASS, FAIL, UNKNOWN, VERIFYING, INCOMPLETE). time_s: seconds the placement took.

A real mistake is placed != truth. Only FAIL counts as caught (on a mistake) or a false alarm (on a correct
placement); UNKNOWN is counted on its own, never folded into either rate (builder's call to change).
    r_J = caught / real mistakes        a_J = false alarms / correct placements
These are the judge's measured rates for verifier.py's r_judge / a_judge placeholders. Small N: preliminary.
Rows hold steps and parts only, never who built.
"""
import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

FIELDS = ("timestamp", "step", "placed", "truth", "verdict", "time_s")
VERDICTS = ("PASS", "FAIL", "UNKNOWN", "VERIFYING", "INCOMPLETE")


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
        f"r_J = {frac(s['caught'], s['real_mistakes'], s['r_J'])}",
        f"a_J = {frac(s['false_alarms'], s['correct'], s['a_J'])}",
        f"r_J/a_J = {ratio}",
        f"total time {s['total_time_s']:.1f} s",
        f"N = {s['placements']}: preliminary, not a measured rate."])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log", help="append one placement")
    lg.add_argument("path")
    lg.add_argument("--step", type=int, required=True)
    lg.add_argument("--placed", required=True)
    lg.add_argument("--truth", required=True)
    lg.add_argument("--verdict", required=True)
    lg.add_argument("--time", type=float, required=True, help="seconds the placement took")
    sm = sub.add_parser("summary", help="print counts and rates")
    sm.add_argument("path")
    args = ap.parse_args(argv)
    if args.cmd == "log":
        EvalLog(args.path).log(args.step, args.placed, args.truth, args.verdict, args.time)
    else:
        print(report(summarize(read_log(args.path))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
