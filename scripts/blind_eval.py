"""Blind evaluation log for the Nov 2 novice trial: one CSV row per placement, then a summary.

    python scripts/blind_eval.py log eval/nov2.csv --step 1 --placed "red wire@T3" --truth "red wire@T2" \
        --verdict FAIL --time 12.4
    python scripts/blind_eval.py summary eval/nov2.csv

placed: what the novice actually put in (observer writes it). truth: what the plan wanted there. verdict: what
Assemvio said (PASS, FAIL, UNKNOWN, VERIFYING, INCOMPLETE). time_s: seconds the placement took.

A real mistake is placed != truth. Only FAIL counts as caught (on a mistake) or a false alarm (on a correct
placement); UNKNOWN is counted on its own, never folded into either rate (builder's call to change).
    r_J = caught / real mistakes        a_J = false alarms / correct placements
These are the judge's measured rates for verifier.py's r_judge / a_judge placeholders. Small N: preliminary.
Rows hold steps and parts only, never who built.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `python scripts/blind_eval.py` finds the package
from assemvio.blind_eval import VERDICTS, EvalLog, read_log, report, summarize  # noqa: E402
from assemvio.redact import redact  # noqa: E402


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
        try:
            EvalLog(args.path).log(args.step, args.placed, args.truth, args.verdict, args.time)
        except ValueError as e:
            print(redact(f"FAIL: {e}"))
            return 1
        return 0
    # Required checks: the log reads, has placements, and every verdict is one Assemvio can give. Exit 1 if not.
    try:
        rows = read_log(args.path)
    except (OSError, KeyError, ValueError, TypeError) as e:
        print(redact(f"FAIL: can't read {args.path}: {type(e).__name__}: {e}"))
        return 1
    bad = sorted({r["verdict"] for r in rows} - set(VERDICTS))
    if not rows or bad:
        print(f"FAIL: {args.path}: " + (f"unknown verdict(s) {bad}" if bad else "no placements"))
        return 1
    print(report(summarize(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
