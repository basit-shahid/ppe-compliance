"""Regression checks for evidence counts and spreadsheet exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from ppe_compliance.reporting import inspection, save_inspection
from ppe_compliance.tracking import WorkerTracker
from test_tracking import observation


class ReportTests(unittest.TestCase):
    def test_repeated_violation_exports_one_episode(self):
        tracker = WorkerTracker()
        events = []
        for index in range(8):
            data = observation("potential violation")
            data["workers"][0]["helmet"] = {"state": "not_detected", "region_visible": True}
            events.extend(tracker.update(data, index / 10)["status_events"])
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            summary = {"tracking_enabled": True, "processed_frames": 8,
                       "worker_observations": {"potential violation": 6, "review required": 2}}
            save_inspection(run, summary)
            with (run / "inspection.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Helmet"], "Flagged")
            book = load_workbook(run / "inspection.xlsx")
            metrics = dict(list(book["Summary"].values)[1:])
            self.assertEqual(metrics["Flagged episodes"], 1)
            self.assertEqual(metrics["Worker observations"], 8)
            self.assertEqual(metrics["Vest flags"], 0)
            self.assertEqual(book["Details"]["D2"].value, "Flagged")
            book.close()

    def test_untracked_and_empty_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            metrics, _, _ = inspection(run, {"tracking_enabled": False})
            self.assertEqual(metrics["Flagged episodes"], "Unavailable")
            save_inspection(run, {"workers": [], "summary": {"workers": 0}})
            book = load_workbook(run / "inspection.xlsx")
            self.assertEqual(book["Details"].max_row, 1)
            book.close()
