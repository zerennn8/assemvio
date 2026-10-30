"""After the rename, no module under assemvio registers a logger under the old name."""
import importlib
import logging
import pkgutil
import unittest

import assemvio


class TestLoggerNames(unittest.TestCase):
    def test_no_logger_under_the_old_name(self):
        for mod in pkgutil.walk_packages(assemvio.__path__, "assemvio."):
            importlib.import_module(mod.name)
        old = "know" + "forge"   # split so the final name grep stays clean
        bad = [n for n in logging.Logger.manager.loggerDict if old in n.lower()]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
