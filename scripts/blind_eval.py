"""Blind evaluation log for the Nov 2 novice trial: one CSV row per placement, then a summary.

    python scripts/blind_eval.py log eval/nov2.csv --step 1 --placed "red wire@T3" --truth "red wire@T2" \
        --verdict FAIL --time 12.4
    python scripts/blind_eval.py summary eval/nov2.csv

placed: what the novice actually put in (observer writes it). truth: what the plan wanted there. verdict: what
Assemvio said (PASS, FAIL, UNKNOWN, UNSURE, VERIFYING, INCOMPLETE). time_s: seconds the placement took.

A real mistake is placed != truth. Only FAIL counts as caught (on a mistake) or a false alarm (on a correct
placement); UNKNOWN is counted on its own, never folded into either rate (builder's call to change).
    r_J = caught / real mistakes        a_J = false alarms / correct placements
With --events logs/events.jsonl, each row's verdict comes from the event log instead (joined on step +
timestamp within 1 s; rows with no logged verdict are listed and left out), and the log's own numbers per
session (PASS / FAIL / UNSURE, time per step, mistakes caught) are printed first.
These are the judge's measured rates for verifier.py's r_judge / a_judge placeholders. Small N: preliminary.
Rows hold steps and parts only, never who built.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `python scripts/blind_eval.py` finds the package
from assemvio.blind_eval import EvalLog, join_events, read_log, report, summarize  # noqa: E402
from assemvio.events import read_events  # noqa: E402
from assemvio.shift_report import event_stats, format_event_stats  # noqa: E402


def read_template(path):
    """Rows (read_log's shape) from eval/blind_eval_template.csv once it is being filled in.

    The template has one row per placement the novice made: round, step, planted (Y/N), mistake_type,
    placed_terminal, placed_colour, verdict_on_screen, t_wall, notes. It has no "truth" column, so truth is
    derived: a correct row (planted N) is its own truth; a planted row's truth is what the novice then placed
    in the same round and step (the correct redo). Rows with no t_wall and no verdict are not run yet and are
    left out. t_wall is the wall-clock time of the placement (ISO), the join key for --events. time_s is 0:
    the template doesn't time placements (the event log does)."""
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    placed = lambda r: f"{r['placed_colour'].strip().lower()} wire@{r['placed_terminal'].strip().upper()}"
    rows = []
    for i, r in enumerate(raw):
        if not (r["t_wall"].strip() or r["verdict_on_screen"].strip()):
            continue
        truth = placed(r)
        if r["planted"].strip().upper() == "Y":
            redo = next((placed(q) for q in raw[i + 1:] if (q["round"], q["step"]) == (r["round"], r["step"])
                         and q["planted"].strip().upper() == "N"), None)
            if redo is None:
                print(f"warning: round {r['round']} step {r['step']}: a planted row with no correct redo after it; "
                      "its truth is unknown, row left out")
                continue
            truth = redo
        rows.append({"timestamp": r["t_wall"].strip(), "step": int(r["step"]), "placed": placed(r), "truth": truth,
                     "verdict": r["verdict_on_screen"].strip().upper(), "time_s": 0.0})
    return rows


def read_rows(path):
    """read_log for the one-row-per-placement CSV `log` writes, read_template for the Nov 2 template."""
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    return read_template(path) if "planted" in header else read_log(path)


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
    sm.add_argument("--events", help="event log (JSONL) to take verdicts from")
    args = ap.parse_args(argv)
    if args.cmd == "log":
        EvalLog(args.path).log(args.step, args.placed, args.truth, args.verdict, args.time)
    elif args.events:
        events = read_events(args.events)
        print(format_event_stats(event_stats(events)))
        rows, unmatched = join_events(read_rows(args.path), events)
        for r in unmatched:
            print(f"no logged verdict: step {r['step']} at {r['timestamp']}")
        print(report(summarize(rows)))
    else:
        print(report(summarize(read_rows(args.path))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
