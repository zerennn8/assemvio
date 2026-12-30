"""Download the two models voice input needs (about 105 MB) into voices/. Run once per computer.

    python scripts/get_voice_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assemvio.voice import models  # noqa: E402


def main():
    if not models.missing():
        print(f"Already here: {models.FOLDER}")
        return 0
    print("Downloading the speech models (about 105 MB)...")
    try:
        models.install()
    except (OSError, ValueError) as e:
        print(f"FAIL: {e}")
        return 1
    print(f"Ready: {models.FOLDER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
