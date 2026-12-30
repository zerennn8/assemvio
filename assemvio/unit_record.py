"""One record per unit built: what was checked, what went wrong on the way, and a photo per step.

    records/<job>/<unit>/record.json, step_<n>.jpg, record.pdf      (gitignored)

UnitRecords is a Mentor observer (mentor._tell). record.json is rewritten after every event, so a crash loses at
most the current step; record.pdf is written when the last step is done. A unit left before that stays
"UNFINISHED". A step says who settled it: the camera, the worker (steps the camera can't check), or a lead, by name,
where the camera wasn't sure. A unit with any lead's approval in it never reads as a plain PASSED.
Records hold steps, parts, results and who approved, never who built.
"""
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import cv2

from .memory import LEAD, RECHECK, REMEMBERED, SEEN, UNREAD, WRONG
from .mentor import _terminal, say_instruction

log = logging.getLogger("assemvio.unit_record")

UNFINISHED, PASSED, PASSED_BY_LEAD = "UNFINISHED", "PASSED", "PASSED WITH LEAD APPROVAL"
LIMITS = ("Assemvio checks which wire is in which terminal, from a photo. It does not check crimps, seating, "
          "torque or electrical continuity.")
# Also what a unit looks like when u was pressed without swapping it: one build must not pass quietly as two.
ALREADY_BUILT = "Every wire was already in place at the first check. Make sure this is not the previous unit again."


def slug(text):
    """A folder name that works on Windows too: letters, digits, dash and underscore, never empty or reserved."""
    name = re.sub(r"[^\w-]+", "-", text.strip()).strip("-_")[:60] or "unnamed"
    return f"{name}_" if re.fullmatch(r"(?i)con|prn|aux|nul|(com|lpt)\d", name) else name


def next_unit(folder):
    """The next serial after the highest all-digit folder name, as at least four digits."""
    taken = [int(p.name) for p in Path(folder).glob("*") if p.is_dir() and re.fullmatch(r"[0-9]+", p.name)]
    return f"{max(taken, default=0) + 1:04d}"


def already_built(done, steps):
    """True if one look settled every step the camera checks (done: the steps it settled, steps: the plan's)."""
    checked = [s.id for s in steps if s.verification != "human"]
    return len(done) > 1 and [s.id for s in done] == checked


def _problem(step, verdict):
    kind = {"FAIL": "Wrong", "INCOMPLETE": "Missing"}.get(verdict.state, "Not sure")
    return f"{kind}: {say_instruction(step, verdict)}"


class UnitRecords:
    def __init__(self, root, job, unit=None, now=datetime.now):
        """unit: the first unit's serial; the ones after it, and it if None, are numbered here."""
        self.root, self.job, self.now = Path(root), job, now
        self._first, self.data, self.folder = unit, None, None

    @property
    def unit(self):
        return self.data["unit"] if self.data else ""

    def __call__(self, kind, **data):
        getattr(self, f"_{kind}")(**data)

    def _stamp(self):
        return self.now().isoformat(timespec="seconds")

    def _plan(self, plan):
        """A build starts: a new unit, in a folder no earlier unit used."""
        parent = self.root / slug(self.job)
        unit, self._first = self._first or next_unit(parent), None
        folder, n = parent / slug(unit), 1
        while True:
            try:
                folder.mkdir(parents=True)
                break
            except FileExistsError:   # the same serial again (a rebuild): never overwrite the earlier record
                n += 1
                folder = parent / f"{slug(unit)}_{n}"
        self.folder, self.steps, self._seen = folder, plan.steps, (None, None)
        self.data = {"job": self.job, "unit": unit, "attempt": n, "result": UNFINISHED, "started": self._stamp(),
                     "finished": None, "note": None, "limits": LIMITS,
                     "decisions": [], "wires": {},
                     "steps": [{"id": s.id, "instruction": s.instruction, "result": "NOT DONE", "by": None,
                                "at": None, "checks": 0, "problems": [], "photo": None, "seen_with": [],
                                "lead_terminals": {}}
                               for s in plan.steps]}
        self._save()

    def _row(self, step):
        return next(r for r in self.data["steps"] if r["id"] == step.id)

    def _check(self, step, verdict, look):
        row = self._row(step)
        row["checks"] += 1
        if verdict.state != "PASS":
            row["problems"].append(_problem(step, verdict))
        self._save()

    def _photo(self, name, look):
        """The look's picture as name in the unit's folder; its name, or None without one."""
        if look is None or look.crop is None:
            return None
        ok, jpg = cv2.imencode(".jpg", look.crop)   # not imwrite: it fails silently on non-ASCII Windows paths
        if not ok:
            return None
        (self.folder / name).write_bytes(jpg.tobytes())
        return name

    def _lead(self, step, lead, right, slots, camera_said, look):
        """A lead settled a "not sure": kept whichever way they decided, with the picture they decided on."""
        n = len(self.data["decisions"]) + 1
        self.data["decisions"].append(
            {"step": step.id, "lead": lead, "decision": "right" if right else "wrong", "at": self._stamp(),
             "terminals": {s: p.part if p else "empty" for s, p in slots.items()}, "camera_said": camera_said,
             "photo": self._photo(f"lead_{n}.jpg", look)})
        if not right:
            self._row(step)["problems"].append(
                f"Wrong: found by {lead} at {', '.join(_terminal(s) for s in slots)}")
        self._save()

    def _lead_ended(self, step, slot, lead, why):
        """The approval stays in the record, with when and why it stopped counting."""
        for d in reversed(self.data["decisions"]):
            if d["lead"] == lead and d["decision"] == "right" and slot in d["terminals"]:
                d.setdefault("ended", []).append({"terminal": slot, "step": step.id, "at": self._stamp(), "why": why})
                break
        self._save()

    def _wires(self, wires, look):
        """What was seen of each wire, and when (memory.Wire), with the photo it was first read right in."""
        old = self.data["wires"]
        for slot, w in sorted(wires.items()):
            first = dict(w.first) if w.first else None
            if first:
                first["photo"] = ((old.get(slot) or {}).get("first") or {}).get("photo")
                if first["photo"] is None and w.now == SEEN:
                    if self._seen[0] is not look:   # one photo per look, however many wires it showed first
                        n = len({x["first"]["photo"] for x in old.values() if x["first"] and x["first"]["photo"]}) + 1
                        self._seen = look, self._photo(f"seen_{n}.jpg", look)
                    first["photo"] = self._seen[1]
            old[slot] = {"part": w.part, "now": w.now, "first": first, "last": w.last, "history": list(w.history)}
        self._save()

    def _done(self, steps, how, look, taken):
        if already_built(steps, self.steps):
            self.data["note"] = ALREADY_BUILT
        photo = self._photo(f"step_{steps[0].id}.jpg", look)
        for s in steps:
            row = self._row(s)
            row.update(result={"camera": "PASSED", "lead": "APPROVED"}.get(how, "CONFIRMED"), by=how,
                       at=self._stamp(), photo=photo, seen_with=[o.id for o in steps if o.id != s.id],
                       lead_terminals=taken)
            if len(steps) > 1 and how == "camera":   # one look settled them all, so none had a check of its own
                row["checks"] += 1
        self._save()

    def _finished(self):
        self.data["finished"] = self._stamp()
        if all(r["result"] in ("PASSED", "CONFIRMED", "APPROVED") for r in self.data["steps"]):
            led = any(r["by"] == "lead" or r["lead_terminals"] for r in self.data["steps"])
            self.data["result"] = PASSED_BY_LEAD if led else PASSED
        self._save()
        write_pdf(self.data, self.folder)

    def _save(self):
        temp = self.folder / "record.json.tmp"
        temp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.folder / "record.json")


WIRE_WORDS = {SEEN: "Read right by the camera",
              REMEMBERED: "Not readable then. Seen earlier, looks unchanged",
              RECHECK: "Not readable then. Changed since it was last read",
              LEAD: "A lead's word, not the camera's", WRONG: "Wrong or missing", UNREAD: "Never read"}


def summary(data):
    """The result line: how many steps the camera passed, and how many a person did."""
    camera = sum(r["by"] == "camera" for r in data["steps"])
    worker = sum(r["by"] == "worker" for r in data["steps"])
    lead = sum(r["by"] == "lead" for r in data["steps"])
    words = f"{camera} of {len(data['steps'])} steps checked by camera"
    words += f", {lead} approved by a lead" if lead else ""
    return words + (f", {worker} confirmed by the worker" if worker else "")


def _result_words(row):
    leads = ", ".join(sorted(set(row["lead_terminals"].values())))
    where = ", ".join(s[1:] for s in row["lead_terminals"])
    words = {"PASSED": "Passed by camera", "CONFIRMED": "Confirmed by worker",
             "APPROVED": f"Approved by {leads}, not by the camera"}.get(row["result"], "Not done")
    if row["lead_terminals"]:
        words += f" (camera not sure of terminal {where})" if row["result"] == "APPROVED" else \
                 f", except terminal {where}: {leads}'s word"
    return words


def write_pdf(data, folder):
    """record.pdf in folder, from the record's data and photos. Returns its path."""
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    # the built-in PDF fonts are Latin-1 only; anything else prints as ? (record.json keeps the real text)
    text = lambda t, style="BodyText": Paragraph(escape(str(t).encode("cp1252", "replace").decode("cp1252")),
                                                 styles[style])
    unit = data["unit"] + (f" (attempt {data['attempt']})" if data["attempt"] > 1 else "")
    story = [text(f"{data['job']}: unit {unit}", "Title"),
             text(f"{data['result']}. {summary(data)}.", "Heading2"),
             text(f"Started {data['started'].replace('T', ' ')}. "
                  f"Finished {(data['finished'] or 'not finished').replace('T', ' ')}."), Spacer(1, 10)]
    if data["note"]:
        story += [text(f"Note: {data['note']}", "Heading4"), Spacer(1, 6)]
    rows = [[text(h, "Heading5") for h in ("Step", "Instruction", "Result", "Checks", "Before it passed")]]
    for r in data["steps"]:
        result = _result_words(r)
        if r["seen_with"]:
            result += f" (same photo as step {', '.join(str(i) for i in r['seen_with'])})"
        rows.append([text(r["id"]), text(r["instruction"]), text(result), text(r["checks"]),
                     [text(p) for p in r["problems"]] or text("None")])
    table = Table(rows, colWidths=[0.5 * inch, 2.2 * inch, 1.5 * inch, 0.75 * inch, 2.25 * inch], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
    story += [table, Spacer(1, 10)]
    if data["wires"]:
        rows = [[text(h, "Heading5") for h in ("Terminal", "Wire", "First read right", "Last read right", "At the last check")]]
        for slot, w in sorted(data["wires"].items(), key=lambda x: (len(x[0]), x[0])):
            when = [f"Step {s['step']}, {s['at'].replace('T', ' ')}" if s else "Never" for s in (w["first"], w["last"])]
            rows.append([text(x) for x in (slot[1:], w["part"], *when, WIRE_WORDS[w["now"]])])
        table = Table(rows, colWidths=[0.75 * inch, 1.1 * inch, 1.6 * inch, 1.6 * inch, 2.15 * inch], repeatRows=1)
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
        story += [text("Each wire", "Heading3"), table, Spacer(1, 10)]
    if data["decisions"]:
        story.append(text("Decided by a person, where the camera was not sure", "Heading3"))
    for d in data["decisions"]:
        holes = ", ".join(f"{_terminal(s)} ({part})" for s, part in d["terminals"].items())
        block = [text(f"Step {d['step']}, {d['at'].replace('T', ' ')}: {d['lead']} looked at {holes} and said it is "
                      f"{d['decision']}.")]
        block += [text(f"That approval stopped counting at step {e['step']}, {e['at'].replace('T', ' ')}: {e['why']}.")
                  for e in d.get("ended", [])]
        if d["photo"]:
            photo = Image(str(Path(folder) / d["photo"]))
            photo._restrictSize(6.5 * inch, 2.6 * inch)
            block += [Spacer(1, 4), photo]
        story.append(KeepTogether(block + [Spacer(1, 10)]))
    story += [text(data["limits"]), Spacer(1, 14)]
    shown = set()
    for r in data["steps"]:
        if not r["photo"] or r["photo"] in shown or r["by"] == "lead":   # a lead's picture is shown above
            continue
        shown.add(r["photo"])
        photo = Image(str(Path(folder) / r["photo"]))
        photo._restrictSize(6.5 * inch, 3.2 * inch)
        ids = [r["id"], *r["seen_with"]]
        story.append(KeepTogether([text(f"Step {', '.join(map(str, ids))} at {r['at'].replace('T', ' ')}",
                                        "Heading4"), photo, Spacer(1, 10)]))
    path = Path(folder) / "record.pdf"
    SimpleDocTemplate(str(path), pagesize=letter, title=f"{data['job']} unit {unit}", leftMargin=0.6 * inch,
                      rightMargin=0.6 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch).build(story)
    return path
