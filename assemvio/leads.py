"""The leads who may settle a "not sure": a name and a PIN each, in config/leads.json (gitignored).

    python scripts/leads.py add "Maria"      asks for a PIN twice
    python scripts/leads.py list
    python scripts/leads.py remove "Maria"

The PIN is stored salted and hashed. It stops a worker from approving their own step by accident or habit; it is not
protection against someone who can copy the file, since four digits are quickly tried.
"""
import hashlib
import hmac
import json
import os
import re
from pathlib import Path

LEADS_JSON = Path(__file__).resolve().parent.parent / "config" / "leads.json"
ROUNDS = 100_000
PIN = re.compile(r"[0-9]{4,8}")


class LeadError(ValueError):
    pass


def _hash(pin, salt):
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), ROUNDS).hex()


def load(path=LEADS_JSON):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _save(leads, path):
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(json.dumps(leads, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def who(pin, leads):
    """The name whose PIN this is, or None."""
    return next((l["name"] for l in leads if hmac.compare_digest(_hash(pin, l["salt"]), l["hash"])), None)


def add(name, pin, path=LEADS_JSON):
    name, leads = " ".join(name.split()), load(path)
    if not name:
        raise LeadError("A lead needs a name.")
    if any(l["name"].casefold() == name.casefold() for l in leads):
        raise LeadError(f"{name} is already a lead. Remove them first to change the PIN.")
    if not PIN.fullmatch(pin):
        raise LeadError("A PIN is 4 to 8 digits.")
    if who(pin, leads):
        raise LeadError("Pick another PIN.")   # the PIN alone says who approved, so no two may share one
    salt = os.urandom(16).hex()
    _save(leads + [{"name": name, "salt": salt, "hash": _hash(pin, salt)}], path)


def remove(name, path=LEADS_JSON):
    leads = load(path)
    left = [l for l in leads if l["name"].casefold() != " ".join(name.split()).casefold()]
    if len(left) == len(leads):
        raise LeadError(f"{name} is not a lead.")
    _save(left, path)
