"""One record per unit built: what was checked, what went wrong on the way, and a photo per step.

    records/<job>/<unit>/record.json, step_<n>.jpg, record.pdf      (gitignored)

UnitRecords is a Mentor observer (mentor._tell). record.json is rewritten after every event, so a crash loses at
most the current step; record.pdf is written when the last step is done. A unit left before that stays
"UNFINISHED". A step says who settled it: the camera, or the worker (steps the camera can't check).
Records hold steps, parts and results, never who built.
"""
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import cv2

from .mentor import say_instruction

log = logging.getLogger("assemvio.unit_record")

UNFINISHED, PASSED = "UNFINISHED", "PASSED"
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
        self.folder = folder
        self.data = {"job": self.job, "unit": unit, "attempt": n, "result": UNFINISHED, "started": self._stamp(),
                     "finished": None, "note": None, "limits": LIMITS,
                     "steps": [{"id": s.id, "instruction": s.instruction, "result": "NOT DONE", "by": None,
                                "at": None, "checks": 0, "problems": [], "photo": None, "seen_with": []}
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

    def _done(self, steps, how, look):
        if len(steps) > 1 and len(steps) == len(self.data["steps"]):
            self.data["note"] = ALREADY_BUILT
        photo = None
        if look is not None and look.crop is not None:
            name = f"step_{steps[0].id}.jpg"
            ok, jpg = cv2.imencode(".jpg", look.crop)   # not imwrite: it fails silently on non-ASCII Windows paths
            if ok:
                (self.folder / name).write_bytes(jpg.tobytes())
                photo = name
        for s in steps:
            row = self._row(s)
            row.update(result="PASSED" if how == "camera" else "CONFIRMED", by=how, at=self._stamp(), photo=photo,
                       seen_with=[o.id for o in steps if o.id != s.id])
            if len(steps) > 1:   # one look settled several steps, so none of them had a check of its own
                row["checks"] += 1
        self._save()

    def _finished(self):
        self.data["finished"] = self._stamp()
        if all(r["result"] in ("PASSED", "CONFIRMED") for r in self.data["steps"]):
            self.data["result"] = PASSED
        self._save()
        write_pdf(self.data, self.folder)

    def _save(self):
        temp = self.folder / "record.json.tmp"
        temp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.folder / "record.json")


def summary(data):
    """The result line: how many steps the camera passed and how many only the worker confirmed."""
    camera = sum(r["by"] == "camera" for r in data["steps"])
    worker = sum(r["by"] == "worker" for r in data["steps"])
    words = f"{camera} of {len(data['steps'])} steps checked by camera"
    return words + (f", {worker} confirmed by the worker" if worker else "")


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
    rows = [[text(h, "Heading5") for h in ("Step", "Instruction", "Result", "Checks", "Problems before it passed")]]
    for r in data["steps"]:
        result = {"PASSED": "Passed by camera", "CONFIRMED": "Confirmed by worker"}.get(r["result"], "Not done")
        if r["seen_with"]:
            result += f" (same photo as step {', '.join(str(i) for i in r['seen_with'])})"
        rows.append([text(r["id"]), text(r["instruction"]), text(result), text(r["checks"]),
                     [text(p) for p in r["problems"]] or text("None")])
    table = Table(rows, colWidths=[0.5 * inch, 2.2 * inch, 1.5 * inch, 0.75 * inch, 2.25 * inch], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
    story += [table, Spacer(1, 10), text(data["limits"]), Spacer(1, 14)]
    shown = set()
    for r in data["steps"]:
        if not r["photo"] or r["photo"] in shown:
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
