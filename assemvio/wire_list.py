"""Job setup from a wire list: a spreadsheet (.csv or .xlsx) with one wire per row becomes a build plan.

    load_job(path) -> (job name, plan dict)     raises WireListError listing every bad row

The first row that names both a colour column and a terminal column is the header; rows above it are ignored.
Column names are matched loosely (COLUMNS). A row this rig can't check (an unknown colour, a terminal the
connector doesn't have) is refused with its row number, never guessed or dropped. The plan goes through
Plan.from_dict like any other plan.
"""
import csv
import io
import re
from pathlib import Path

from . import hardware
from .plan import allowed_colours, validate_plan

SUFFIXES = (".csv", ".xlsx")
COLUMNS = {
    "order": ("step", "order", "seq", "sequence", "no", "#"),
    "colour": ("colour", "color", "wire colour", "wire color", "wire"),
    "terminal": ("terminal", "hole", "pin", "position", "cavity", "to", "to terminal", "to pin", "to hole"),
    "note": ("note", "notes", "comment", "comments", "instruction"),
}
# IEC 60757 letter codes, as wire lists often print them
CODES = {"rd": "red", "bu": "blue", "ye": "yellow", "gn": "green", "bk": "black", "wh": "white", "og": "orange",
         "bn": "brown", "gy": "grey", "vt": "purple", "pk": "pink", "gray": "grey", "violet": "purple"}   # one name per colour, as capture_set.py has them
TERMINAL = re.compile(r"(?:t|terminal|hole|pin)?\s*0*(\d+)(?:\.0+)?", re.IGNORECASE)


class WireListError(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


def _text(cell):
    return "" if cell is None else str(cell).strip()


def _csv_rows(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")   # Excel's plain "CSV" on Windows
    first = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(",;\t", key=first.count)
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


def _xlsx_rows(path):
    import openpyxl
    try:
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as e:   # openpyxl raises zipfile, KeyError and its own types for a damaged file
        raise WireListError([f"{path.name} can't be opened as an Excel file ({type(e).__name__})."]) from e
    try:
        return [list(row) for row in book.worksheets[0].iter_rows(values_only=True)]
    finally:
        book.close()


def _header(rows):
    """(index of the header row, {column: cell index}); colour and terminal are required."""
    for i, row in enumerate(rows):
        names = [re.sub(r"[\s_]+", " ", _text(c).lower()).strip(" .:") for c in row]
        found = {}
        for column, aliases in COLUMNS.items():
            hit = next((names.index(a) for a in aliases if a in names), None)
            if hit is not None:
                found[column] = hit
        if "colour" in found and "terminal" in found:
            return i, found
    raise WireListError(["No header row found. The sheet needs a row naming a Colour column and a Terminal column."])


def _colour(text):
    word = re.sub(r"\s+wire$", "", text.lower()).strip()
    return CODES.get(word, word)


def rows_to_plan(rows):
    """The plan dict for the sheet's rows (lists of cells). Raises WireListError naming every bad row."""
    top, columns = _header(rows)
    cell = lambda row, name: _text(row[columns[name]]) if name in columns and columns[name] < len(row) else ""
    wires, problems, used = [], [], {}
    colours = allowed_colours()
    for number, row in enumerate(rows[top + 1:], top + 2):   # the row number the spreadsheet shows
        if not any(_text(c) for c in row):
            continue
        colour, terminal, order = _colour(cell(row, "colour")), cell(row, "terminal"), cell(row, "order")
        bad = []
        if not colour:
            bad.append("no wire colour")
        elif colour not in colours:
            bad.append(f"the camera can't check a {colour!r} wire here (it can check {', '.join(colours)})")
        match = TERMINAL.fullmatch(terminal)
        slot = f"T{int(match[1])}" if match else None
        if slot not in hardware.TERMINALS:
            bad.append(f"terminal {terminal or '(blank)'!r} is not 1 to {len(hardware.TERMINALS)}")
        elif slot in used:
            bad.append(f"terminal {slot[1:]} already has a wire from row {used[slot]}")
        else:
            used[slot] = number
        position = None
        if "order" in columns:
            try:
                position = float(order)
            except ValueError:
                bad.append(f"step {order or '(blank)'!r} is not a number")
        if bad:
            problems.append(f"Row {number}: {'; '.join(bad)}.")
        else:
            wires.append((position, colour, slot, cell(row, "note")))
    if problems:
        raise WireListError(problems)
    if not wires:
        raise WireListError(["The sheet has a header but no wires."])
    if "order" in columns:
        wires.sort(key=lambda w: w[0])   # stable: equal numbers keep the sheet's order
    steps = []
    for i, (_, colour, slot, note) in enumerate(wires, 1):
        words = f"{colour.capitalize()} wire into terminal {slot[1:]}."
        if note:
            words += f" {note}" if note[-1] in ".!?" else f" {note}."
        steps.append({"id": i, "instruction": words, "place": [{"slot": slot, "part": f"{colour} wire"}],
                      "verification": "visual"})
    plan = {"steps": steps}
    errors = validate_plan(plan)
    if errors:
        raise WireListError(errors)
    return plan


def load_job(path):
    """(job name, plan dict) from a wire list; the job is named after the file."""
    path = Path(path)
    if path.suffix.lower() not in SUFFIXES:
        raise WireListError([f"{path.name}: a wire list is a .csv or .xlsx file."])
    if not path.is_file():
        raise WireListError([f"{path} does not exist."])
    rows = _csv_rows(path) if path.suffix.lower() == ".csv" else _xlsx_rows(path)
    return re.sub(r"[_\s]+", " ", path.stem).strip() or "Job", rows_to_plan(rows)
