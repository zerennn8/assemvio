"""Talk to the microphone and see what Assemvio hears: the words, the command they are (or none). No camera.

    python scripts/voice_check.py        Ctrl+C stops
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assemvio.voice import commands, models  # noqa: E402
from assemvio.voice.ears import FAILED, Ears  # noqa: E402


def main():
    if models.missing():
        print("Voice input needs its models once: python scripts/get_voice_models.py")
        return 1
    ears, state = Ears(models.Recognizer, models.SileroVad), None
    ears.start()
    try:
        while state != FAILED:
            if ears.state != state:
                state = ears.state
                print(f"[{state}]")
            for text in ears.heard():
                found = commands.parse(text)
                print(f"  {text!r} -> {found.kind if found else 'not a command'}")
            time.sleep(0.05)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        ears.stop()


if __name__ == "__main__":
    sys.exit(main())
