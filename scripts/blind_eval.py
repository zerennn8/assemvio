"""Blind evaluation log for the Nov 2 novice trial: one CSV row per placement, then a summary.

    python scripts/blind_eval.py log eval/nov2.csv --step 1 --placed "red wire@T3" --truth "red wire@T2" \
        --verdict FAIL --time 12.4
    python scripts/blind_eval.py summary eval/nov2.csv
    python scripts/blind_eval.py summary eval/blind_eval_template.csv --round-logs A=logs\\a.jsonl B=logs\\b.jsonl

placed: what the novice actually put in (observer writes it). truth: what the plan wanted there. verdict: what
Assemvio said (PASS, FAIL, UNKNOWN, UNSURE, VERIFYING, INCOMPLETE). time_s: seconds the placement took.

A real mistake is placed != truth. Only FAIL counts as caught (on a mistake) or a false alarm (on a correct
placement); UNKNOWN is counted on its own, never folded into either rate (builder's call to change).
    r_J = caught / real mistakes        a_J = false alarms / correct placements
With --events logs/events.jsonl (a CSV from `log`), each row's verdict comes from the event log instead (joined
on step + timestamp within 1 s; rows with no logged verdict are listed and left out), and the log's own numbers
per session (PASS / FAIL / UNSURE, time per step, mistakes caught) are printed first.

The template (eval/blind_eval_template.csv) joins by ORDER instead: --round-logs A=file B=file ... gives each
round its own event log, and row k of a round takes the k-th verdict event in that round's file. The template's
t_wall and verdict_on_screen are then optional: the log fills them. A round whose row count and verdict count
differ is printed side by side and skipped. A round with no log counts only rows whose verdict_on_screen was typed.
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


def read_template(path, include_unrun=False):
    """Rows (read_log's shape, plus "round") from eval/blind_eval_template.csv.

    The template has one row per placement the novice made: round, step, planted (Y/N), mistake_type,
    placed_terminal, placed_colour, verdict_on_screen, t_wall, notes. verdict_on_screen and t_wall are optional
    (the columns may even be missing): the round's event log fills them. There is no "truth" column, so truth is
    derived: a correct row (planted N) is its own truth; a planted row's truth is what the novice then placed in
    the same round and step (the correct redo), or None if there is no redo. Rows with no t_wall and no verdict
    are not run yet and are left out unless include_unrun. time_s is 0: the template doesn't time placements."""
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    get = lambda r, k: (r.get(k) or "").strip()
    placed = lambda r: f"{get(r, 'placed_colour').lower()} wire@{get(r, 'placed_terminal').upper()}"
    rows = []
    for i, r in enumerate(raw):
        if not include_unrun and not (get(r, "t_wall") or get(r, "verdict_on_screen")):
            continue
        truth = placed(r)
        if get(r, "planted").upper() == "Y":
            truth = next((placed(q) for q in raw[i + 1:] if (get(q, "round"), get(q, "step")) ==
                          (get(r, "round"), get(r, "step")) and get(q, "planted").upper() == "N"), None)
        rows.append({"round": get(r, "round").upper(), "timestamp": get(r, "t_wall"), "step": int(get(r, "step")),
                     "placed": placed(r), "truth": truth, "verdict": get(r, "verdict_on_screen").upper(),
                     "time_s": 0.0})
    return rows


def with_truth(rows):
    """rows without the ones whose truth is unknown (a planted placement with no correct redo after it)."""
    for r in rows:
        if r["truth"] is None:
            print(f"warning: round {r['round']} step {r['step']}: a planted row with no correct redo after it; "
                  "its truth is unknown, row left out")
    return [r for r in rows if r["truth"] is not None]


def read_rows(path):
    """read_log for the one-row-per-placement CSV `log` writes, read_template for the Nov 2 template."""
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    return with_truth(read_template(path)) if "planted" in header else read_log(path)


def is_template(path):
    with open(path, newline="") as f:
        return "planted" in next(csv.reader(f), [])


def round_log(text):
    """argparse type for A=path: (round letter, path). The path may hold '=' and drive letters, so split once."""
    letter, sep, path = text.partition("=")
    if not sep or not letter.strip() or not path.strip():
        raise argparse.ArgumentTypeError(f"{text!r}: write it as ROUND=FILE, e.g. A=logs\\a.jsonl")
    return letter.strip().upper(), path.strip()


def _side_by_side(letter, mine, verdicts):
    print(f"round {letter}: {len(mine)} rows | {len(verdicts)} verdict events")
    for k in range(max(len(mine), len(verdicts))):
        left = f"{k + 1}  step {mine[k]['step']}  {mine[k]['placed']}" if k < len(mine) else "(no row)"
        right = (f"step {verdicts[k]['step_id']}  {str(verdicts[k]['payload'].get('state', '')).upper()}"
                 if k < len(verdicts) else "(no verdict)")
        print(f"  {left:<32}| {right}")


def join_by_order(rows, logs):
    """(rows with their verdicts, events used). Row k of a round takes the k-th verdict event in that round's
    file (file order, never wall time). The log's verdict wins over a typed verdict_on_screen, and says so when
    they differ. A round whose counts differ is printed side by side and skipped; a round with no log keeps only
    rows whose verdict was typed."""
    have = {r["round"] for r in rows}
    for letter in logs:
        if letter not in have:
            print(f"warning: --round-logs names round {letter}, which the CSV does not have")
    joined, used = [], []
    for letter in sorted(have):
        mine = [r for r in rows if r["round"] == letter]
        if letter not in logs:
            joined += [r for r in mine if r["verdict"]]
            continue
        events = read_events(logs[letter])
        verdicts = [e for e in events if e["kind"] == "verdict"]
        if len(verdicts) != len(mine):
            print(f"warning: round {letter}: {len(mine)} rows but {len(verdicts)} verdicts; round skipped")
            _side_by_side(letter, mine, verdicts)
            continue
        used += events
        for k, (r, e) in enumerate(zip(mine, verdicts), 1):
            state = str(e["payload"].get("state", "")).upper()
            if r["verdict"] and r["verdict"] != state:
                print(f"warning: round {letter} row {k}: verdict_on_screen says {r['verdict']}, "
                      f"the log says {state}; using the log")
            if str(e["step_id"]) != str(r["step"]):
                print(f"warning: round {letter} row {k}: step {r['step']} but the log's verdict is for step "
                      f"{e['step_id']}")
            joined.append(dict(r, verdict=state, timestamp=e["t_wall"], session_id=e["session_id"]))
    return with_truth(joined), used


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
    sm.add_argument("--events", help="event log (JSONL) to take verdicts from (a CSV written by `log`)")
    sm.add_argument("--round-logs", nargs="+", type=round_log, metavar="ROUND=FILE",
                    help="the template's rounds: one event log per round, joined by order (A=logs\\a.jsonl ...)")
    args = ap.parse_args(argv)
    if args.cmd == "log":
        EvalLog(args.path).log(args.step, args.placed, args.truth, args.verdict, args.time)
    elif args.round_logs:
        if not is_template(args.path):
            print("--round-logs is for the template (eval/blind_eval_template.csv); use --events for a `log` CSV")
            return 2
        rows, used = join_by_order(read_template(args.path, include_unrun=True), dict(args.round_logs))
        print(format_event_stats(event_stats(used)))
        print(report(summarize(rows)))
    elif args.events:
        if is_template(args.path):
            print("the template joins by order: use --round-logs A=FILE B=FILE ... (--events joins on wall time)")
            return 2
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
