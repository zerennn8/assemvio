"""Voice demo: hold SPACE, ask "what do I do next?", hear a canned reply. Esc quits.

Run from the repo root with earbuds set as the default output device:

    python scripts/voice_demo.py

Done when it works 3 times in a row: the right words printed, the reply
spoken, and no echo (the reply never shows up as your next transcript).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from assemvio.redact import install as install_redaction, redact  # noqa: E402
from assemvio import voice  # noqa: E402
from assemvio.voice.api import get_client  # noqa: E402

CANNED_REPLY = "Next, take the red wire and push it into slot three."


def flush_typed_keys() -> None:
    """Throw away the spaces the terminal collected while SPACE was held."""
    try:
        if sys.platform == "win32":
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
        elif sys.stdin.isatty():
            import termios

            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    install_redaction()   # every handler masks keys
    client = get_client()
    if not client.config.api_key:
        print("META_API_KEY is missing from .env (repo root).")
        return 1

    print("\nHold SPACE and speak, release to stop. Esc quits.")
    print(f"API budget: {client.calls_remaining} of {client.config.max_api_calls} calls left.\n")

    turns = 0
    while True:
        utterance = voice.listen()
        flush_typed_keys()
        if voice.was_cancelled():
            break
        if utterance is None:
            if client.calls_remaining == 0:
                print("API budget used up (MAX_API_CALLS). Stopping.")
                break
            print("  (didn't catch that; hold SPACE and try again)\n")
            continue

        turns += 1
        print(f'[{turns}] You said: "{utterance.text}"')
        print(f"     Reply:    {CANNED_REPLY}")
        voice.speak(CANNED_REPLY)
        print()

    print(f"\nBye. {turns} turn(s), {voice.api_calls_used()} API call(s) used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
