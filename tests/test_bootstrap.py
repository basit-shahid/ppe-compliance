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


    def test_release_download_with_wrong_hash_is_rejected(self):
        def fake_download(url, destination):
            Path(destination).write_bytes(b"tampered")
        with mock.patch.object(bootstrap, "fetch", fake_download):
            result, output = self.run_quietly(None, bootstrap.RELEASE_WEIGHTS_URL)
        self.assertFalse(result)
        self.assertFalse(self.target.exists())
        self.assertIn("does not match the published SHA-256", output)

    def test_failed_download_warns_instead_of_crashing(self):
        def failing_download(url, destination):
            raise OSError("network down")
        with mock.patch.object(bootstrap, "fetch", failing_download):
            result, output = self.run_quietly(None, "https://example.invalid/best.pt")
        self.assertFalse(result)
        self.assertIn("download failed", output)

    def test_release_hash_is_a_known_model(self):
        self.assertIn(bootstrap.RELEASE_WEIGHTS_SHA256, bootstrap.KNOWN_WEIGHTS)


    def test_fetch_retries_then_succeeds(self):
        calls = []

        class Response(io.BytesIO):
            headers = {"Content-Length": "5"}
            def __enter__(self): return self
            def __exit__(self, *exc): return False

        def flaky_urlopen(url, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise TimeoutError("read timed out")
            return Response(b"hello")
        destination = Path(self.temp.name)/"out.bin"
        with mock.patch.object(bootstrap.urllib.request, "urlopen", flaky_urlopen), redirect_stdout(io.StringIO()):
            bootstrap.fetch("https://example.invalid/x", destination)
        self.assertEqual(destination.read_bytes(), b"hello")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(timeout > 0 for timeout in calls))

    def test_fetch_rejects_truncated_download(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "10"}
            def __enter__(self): return self
            def __exit__(self, *exc): return False
        destination = Path(self.temp.name)/"out.bin"
        with mock.patch.object(bootstrap.urllib.request, "urlopen", lambda url, timeout: Response(b"short")), \
                redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            bootstrap.fetch("https://example.invalid/x", destination, attempts=2)


if __name__ == "__main__":
    unittest.main()
