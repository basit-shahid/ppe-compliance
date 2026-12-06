"""Tests for the installer's weights handling (scripts/bootstrap.py)."""
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "bootstrap", Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py")
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


class PlaceWeightsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.target = self.root / "models" / "best.pt"
        patcher = mock.patch.object(bootstrap, "WEIGHTS", self.target)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp.cleanup)

    def run_quietly(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            result = bootstrap.place_weights(*args)
        return result, output.getvalue()

    def test_missing_weights_warns_and_returns_false(self):
        result, output = self.run_quietly(None, None)
        self.assertFalse(result)
        self.assertIn("models/best.pt is missing", output)

    def test_copies_weights_and_backs_up_existing_file(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"old")
        source = self.root / "new.pt"
        source.write_bytes(b"new")
        result, output = self.run_quietly(str(source), None)
        self.assertTrue(result)
        self.assertEqual(self.target.read_bytes(), b"new")
        self.assertEqual((self.target.parent / "best.previous.pt").read_bytes(), b"old")
        self.assertIn("unknown file", output)

    def test_missing_source_file_exits(self):
        with self.assertRaises(SystemExit):
            self.run_quietly(str(self.root / "nope.pt"), None)

    def test_known_hashes_are_labelled(self):
        self.assertEqual(len(bootstrap.KNOWN_WEIGHTS), 2)
        for digest in bootstrap.KNOWN_WEIGHTS:
            self.assertEqual(len(digest), 64)


if __name__ == "__main__":
    unittest.main()
