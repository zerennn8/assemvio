"""Scrub the words of ignored voice utterances out of existing event logs.

    python scripts/scrub_logs.py [logs]

Strict voice mode (voice-privacy) never stores what was said when it maps to NONE, only "(N words)". Logs written
before that still hold the text. This rewrites every *.jsonl in the folder (default logs/): each event whose
payload is a voice utterance with intent "ignored" gets its text replaced by "(N words)". Every other line is
kept byte for byte, malformed ones too. Running it twice scrubs nothing the second time. Prints how many it
scrubbed. Exit 2 if the folder doesn't exist.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRUBBED = re.compile(r"^\(\d+ words\)$")


def scrub_line(line):
    """(line, True) if it was an ignored utterance with its words still in; else (line, False) unchanged."""
    try:
        event = json.loads(line)
        payload = event["payload"]
        text = payload["text"]
    except (ValueError, KeyError, TypeError):
        return line, False
    if (not isinstance(payload, dict) or payload.get("source") != "voice" or payload.get("intent") != "ignored"
            or not isinstance(text, str) or SCRUBBED.match(text)):
        return line, False
    payload["text"] = f"({len(text.split())} words)"
    return json.dumps(event), True


def scrub_file(path):
    lines = path.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    out, n = [], 0
    for line in lines:
        new, hit = scrub_line(line)
        out.append(new)
        n += hit
    if n:
        path.write_text("\n".join(out) + "\n", encoding="utf-8", errors="surrogateescape")
    return n


def main(argv=None):
    argv = sys.argv if argv is None else argv
    folder = Path(argv[1]) if len(argv) > 1 else ROOT / "logs"
    if not folder.is_dir():
        print(f"no such folder: {folder}")
        return 2
    total = sum(scrub_file(p) for p in sorted(folder.glob("*.jsonl")))
    print(f"scrubbed {total} ignored utterance(s) in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
