"""Time the voice: first audio and total, for a 28-char and an 80-char line (target: first audio < 0.5 s on 28).

    python scripts/tts_bench.py              # Piper if its model is present, else says so; plays through speakers
    python scripts/tts_bench.py --old        # the pyttsx3 voice too (total time only: it can't report first audio)
    python scripts/tts_bench.py --repeat 5   # the first Piper call includes loading the model; later ones don't
    python scripts/tts_bench.py --model voices/en_US-norman-medium.onnx   # a voice other than ASSEMVIO_PIPER_MODEL
    python scripts/tts_bench.py --no-play    # no output device: time synthesis to the first chunk only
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


def null_play(chunks, on_first):
    """tts_piper.play_chunks without a device: on_first() when the first chunk exists, then drain the rest.
    So "first audio" here is synthesis of the first sentence; a real output adds the stream open + buffer."""
    first = True
    for _ in chunks:
        if first:
            on_first()
            first = False


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--old", action="store_true", help="also time the pyttsx3 voice")
    ap.add_argument("--model", type=Path, default=None, help="a Piper .onnx (its .onnx.json beside it)")
    ap.add_argument("--no-play", action="store_true", help="synthesize only; no sound device needed")
    return ap.parse_args(argv)


def main(argv=None, load=None):
    args = parse(argv)
    kw = {}
    if args.no_play:
        kw["play"] = null_play
    if load is not None:
        kw["load"] = load
    speak = tts_piper.make_speak(args.model, **kw)
    first_label = "first chunk" if args.no_play else "first audio"
    if speak.failed:
        print(f"no Piper model at {speak.path}: set {tts_piper.MODEL_ENV} or download a voice (see tts_piper.py)")
    else:
        print(f"voice {speak.path.name}" + ("  (--no-play: synthesis only, no output device)" if args.no_play else ""))
        speak("Ready.")   # load the model once, outside the timings
        for line in LINES:
            firsts, totals = [], []
            for _ in range(args.repeat):
                speak(line)
                firsts.append(speak.first_audio_s)
                totals.append(speak.total_s)
            f = statistics.median(firsts)
            ok = "OK" if len(line) > 30 or f < TARGET_S else "OVER TARGET"
            print(f"piper  {len(line):3d} chars  {first_label} {f:.2f} s  total {statistics.median(totals):.2f} s  {ok}")
    if args.old:
        from assemvio.voice.tts import speak as old
        for line in LINES:
            t = time.perf_counter()
            old(line)
            print(f"old    {len(line):3d} chars  total {time.perf_counter() - t:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
