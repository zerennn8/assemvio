"""assemvio/wire_list.py: a spreadsheet becomes a plan, and a row the rig can't check is refused by number."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import openpyxl

from assemvio import hardware, plan as plan_module
from assemvio.plan import Plan
from assemvio.wire_list import WireListError, load_job, rows_to_plan

HEAD = ["Step", "Wire Color", "Pin", "Notes"]


def placed(plan):
    return [(s["place"][0]["slot"], s["place"][0]["part"]) for s in plan["steps"]]


class RowsTests(unittest.TestCase):
    def problems(self, *rows):
        with self.assertRaises(WireListError) as e:
            rows_to_plan(list(rows))
        return e.exception.problems

    def test_rows_become_steps_in_the_order_column_s_order(self):
        plan = rows_to_plan([["Rev C"], HEAD, [2, "Blue", 3, None], [None] * 4, [1, "RD", "T2", "Push hard"]])
        self.assertEqual(placed(plan), [("T2", "red wire"), ("T3", "blue wire")])
        self.assertEqual(plan["steps"][0]["instruction"], "Red wire into terminal 2. Push hard.")
        self.assertEqual(len(Plan.from_dict(plan, None).steps), 2)

    def test_without_an_order_column_the_sheet_s_order_is_kept(self):
        self.assertEqual(placed(rows_to_plan([["Colour", "Terminal"], ["yellow wire", "Hole 5"], ["red", 1.0]])),
                         [("T5", "yellow wire"), ("T1", "red wire")])

    def test_every_bad_row_is_named_with_the_spreadsheet_s_row_number(self):
        problems = self.problems(HEAD, [1, "purple", 2, ""], [2, "red", 99, ""], [3, "red", "X1:4", ""],
                                 ["", "blue", 4, ""], [5, "", 6, ""])
        self.assertEqual([p.split(":")[0] for p in problems], [f"Row {n}" for n in range(2, 7)])

    def test_two_wires_in_one_terminal_are_refused(self):
        self.assertIn("already has a wire from row 2", self.problems(HEAD, [1, "red", 2], [2, "blue", 2])[0])

    def test_no_header_and_no_wires_are_refused(self):
        self.assertIn("header", self.problems(["red", 2])[0])
        self.assertIn("no wires", self.problems(HEAD)[0])

    def test_green_only_where_the_connector_has_a_model_that_learned_it(self):
        rows = [["Colour", "Terminal"], ["green", 1]]
        with mock.patch.object(hardware, "wire_model_json", lambda: None):
            self.assertIn("green", self.problems(*rows)[0])
        with mock.patch.object(hardware, "wire_model_json", lambda: hardware.CONFIG / "wire_model_6.json"):
            self.assertEqual(plan_module.allowed_colours(), ("red", "blue", "yellow", "green"))
            self.assertEqual(placed(rows_to_plan(rows)), [("T1", "green wire")])


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_excel_and_csv_read_the_same(self):
        book = openpyxl.Workbook()
        for row in (HEAD, [1, "red", 2, "x"], [2, "blue", 3, None]):
            book.active.append(row)
        book.save(self.dir / "Pump_panel A.xlsx")
        (self.dir / "Pump_panel A.csv").write_bytes("\ufeffStep;Wire Color;Pin;Notes\r\n1;red;2;x\r\n2;blue;3;\r\n".encode())
        a, b = load_job(self.dir / "Pump_panel A.xlsx"), load_job(self.dir / "Pump_panel A.csv")
        self.assertEqual(a, b)
        self.assertEqual(a[0], "Pump panel A")

    def test_a_damaged_missing_or_other_file_says_so(self):
        (self.dir / "bad.xlsx").write_text("not a workbook")
        for name in ("bad.xlsx", "gone.csv", "list.pdf"):
            with self.assertRaises(WireListError):
                load_job(self.dir / name)

    def test_the_example_loads(self):
        _, plan = load_job(hardware.CONFIG / "wire_list_example.csv")
        self.assertEqual(len(json.loads(json.dumps(plan))["steps"]), 3)


if __name__ == "__main__":
    unittest.main()
