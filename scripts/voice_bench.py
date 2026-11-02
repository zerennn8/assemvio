"""Voice latency bench (manual, real mic): end of speech -> intent, per utterance. Target p50 < 1.5 s.

    python scripts/voice_bench.py                      # 20 utterances, cap from ASSEMVIO_VOICE_MAX in .env
    python scripts/voice_bench.py --count 10 --max-calls 1 --csv debug/voice_bench.csv

Say each prompted phrase in a normal voice, then pause. The Listener (Muse Voice Transcribe realtime,
ENDPOINTING) decides when you stopped; latency is time.monotonic() at on_intent minus the capture time of
your last voiced mic frame. The whole run is one realtime session: one call in the daily ledger.
Cost is per hour of audio ($0.18/h), so a 2-minute run is under a cent. Ctrl+C ends early and still reports.
"""
import argparse
import csv
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assemvio.voice.intents import Kind   # noqa: E402

TARGET_P50_MS = 1500
PROMPTS = (   # cycled in order; the expected kind is what parse() should return for it
    ("check", Kind.CHECK),
    ("say that again", Kind.REPEAT),
    ("confirmed", Kind.CONFIRM),
    ("what goes in terminal two?", Kind.QUESTION),
    ("learn red wire into terminal one", Kind.LEARN),
    ("done teaching", Kind.DONE_TEACHING),
)


def percentile(values, q):
    """Linear interpolation between closest ranks (numpy's default). None for no values."""
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def format_row(n, latency_ms, intent, transcript, expected):
    row = f"{n:3d} {latency_ms:6.0f} ms  {intent.kind.value:<9s} {transcript!r}  (said: {expected.value})"
    return row if intent.kind == expected else row + "  MISHEARD"


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=20, help="utterances before the report (default 20)")
    ap.add_argument("--max-calls", type=int, default=None,
                    help="cap for this run: sets ASSEMVIO_VOICE_MAX before .env loads (the .env never overrides it)")
    ap.add_argument("--csv", type=Path, default=None, help="also write rows here (debug/ is gitignored)")
    args = ap.parse_args(argv)
    if args.max_calls is not None:
        os.environ["ASSEMVIO_VOICE_MAX"] = str(args.max_calls)
    return args


def _default_listener(on_intent):
    from assemvio.voice.listener import Listener
    return Listener(on_intent)


def main(argv=None, make_listener=None):
    args = parse(argv)
    rows, done, lock = [], threading.Event(), threading.Lock()

    def on_intent(intent, transcript, t):
        latency_ms = (time.monotonic() - t) * 1000
        with lock:
            if len(rows) >= args.count:
                return
            expected = PROMPTS[len(rows) % len(PROMPTS)][1]
            rows.append((len(rows) + 1, latency_ms, intent, transcript, expected))
            print(format_row(*rows[-1]), flush=True)
            if len(rows) >= args.count:
                done.set()
            else:
                print(f"    say: {PROMPTS[len(rows) % len(PROMPTS)][0]!r}", flush=True)

    lst = (make_listener or _default_listener)(on_intent)
    print(f"voice bench: {args.count} utterances. Earbuds in; say each phrase, then pause. Ctrl+C ends early.")
    print(f"    say: {PROMPTS[0][0]!r}", flush=True)
    lst.start()
    try:
        while not done.wait(0.2):
            if not lst.running:
                break
    except KeyboardInterrupt:
        print("\n(stopped early)")
    finally:
        status = lst.status
        lst.stop()

    if not rows:
        print(f"listener stopped: {status} (no utterances heard)")
        return 1 if status not in ("running", "stopped") else 0

    latencies = [r[1] for r in rows]
    p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
    right = sum(1 for r in rows if r[2].kind == r[4])
    print(f"\nn={len(rows)}  p50 {p50:.0f} ms  p95 {p95:.0f} ms  max {max(latencies):.0f} ms")
    print(f"target p50 < {TARGET_P50_MS} ms: {'OK' if p50 < TARGET_P50_MS else 'OVER'}")
    print(f"heard right: {right}/{len(rows)}")
    print(f"realtime sessions (ledger calls): {getattr(lst, 'sessions', '?')}")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["n", "latency_ms", "intent", "transcript", "expected"])
            for n, ms, intent, text, expected in rows:
                w.writerow([n, f"{ms:.0f}", intent.kind.value, text, expected.value])
        print(f"rows written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
