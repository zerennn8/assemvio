"""pyproject.toml: dependencies are requirements.txt's pins, and assemvio-mentor points at mentor_demo.main."""
import importlib
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPyproject(unittest.TestCase):
    def setUp(self):
        self.project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]

    def test_dependencies_are_requirements_txt(self):
        reqs = [l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines()
                if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(self.project["dependencies"], reqs)

    def test_mentor_entry_point_is_mentor_demo_main(self):
        mod, func = self.project["scripts"]["assemvio-mentor"].split(":")
        self.assertIs(getattr(importlib.import_module(mod), func), importlib.import_module("scripts.mentor_demo").main)

    def test_mentor_main_parses_sys_argv_when_called_bare(self):
        from unittest import mock
        from scripts import mentor_demo
        with mock.patch("sys.argv", ["assemvio-mentor", "--help"]), self.assertRaises(SystemExit) as e, \
                mock.patch("sys.stdout"):
            mentor_demo.main()
        self.assertEqual(e.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
