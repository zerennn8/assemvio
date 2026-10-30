"""Time the voice: first audio and total, for a 28-char and an 80-char line (target: first audio < 0.5 s on 28).

    python scripts/tts_bench.py              # Piper if its model is present, else says so; plays through speakers
    python scripts/tts_bench.py --old        # the pyttsx3 voice too (total time only: it can't report first audio)
    python scripts/tts_bench.py --repeat 5   # the first Piper call includes loading the model; later ones don't
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assemvio import tts_piper   # noqa: E402

LINES = ("Step 2 done. Blue wire next.",
         "Move red wire from terminal 3 to 2. Then press n so I can check it again for us.")
TARGET_S = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--old", action="store_true", help="also time the pyttsx3 voice")
    args = ap.parse_args(argv)
    speak = tts_piper.make_speak()
    failed = speak.failed   # required: Piper loads and the 28-char line's first audio is under TARGET_S
    if speak.failed:
        print(f"no Piper model at {speak.path}: set {tts_piper.MODEL_ENV} or download a voice (see tts_piper.py)")
    else:
        speak("Ready.")   # load the model once, outside the timings
        for line in LINES:
            firsts, totals = [], []
            for _ in range(args.repeat):
                speak(line)
                firsts.append(speak.first_audio_s)
                totals.append(speak.total_s)
            f = statistics.median(firsts)
            ok = "OK" if len(line) > 30 or f < TARGET_S else "OVER TARGET"
            failed = failed or ok != "OK"
            print(f"piper  {len(line):3d} chars  first audio {f:.2f} s  total {statistics.median(totals):.2f} s  {ok}")
    if args.old:
        from assemvio.voice.tts import speak as old
        for line in LINES:
            t = time.perf_counter()
            old(line)
            print(f"old    {len(line):3d} chars  total {time.perf_counter() - t:.2f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
