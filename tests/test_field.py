"""Local-site testing support: slow analysis rates, network cameras, field-test scoring."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ppe_compliance.tracking import WorkerTracker
from ppe_compliance.video_pipeline import is_stream_url, redact_url, snapshot_due
from test_tracking import observation

spec = importlib.util.spec_from_file_location("field_test", Path(__file__).parents[1]/"scripts"/"field_test.py")
field_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(field_test)


class SlowAnalysisTrackingTests(unittest.TestCase):
    def test_fast_rate_keeps_original_limits(self):
        tracker = WorkerTracker()
        for index in range(10):
            tracker.update(observation(), index*.1)
        self.assertEqual(tracker.time_limits(), (.5, 1.2))

    def test_slow_laptop_or_stream_keeps_the_same_worker_id(self):
        tracker = WorkerTracker()
        ids = set()
        at = 0.
        for gap in [.7]*8 + [1.6] + [.7]*4:   # ~1.4 analyses/s with one stall
            at += gap
            ids.add(tracker.update(observation(), at)["workers"][0]["track_id"])
        self.assertEqual(ids, {"T001"})

    def test_limits_are_capped(self):
        tracker = WorkerTracker()
        for index in range(20):
            tracker.update(observation(), index*30.)
        self.assertLessEqual(tracker.time_limits()[1], 12.)


class StreamUrlTests(unittest.TestCase):
    def test_stream_detection(self):
        self.assertTrue(is_stream_url("rtsp://192.168.1.64:554/Streaming/Channels/101"))
        self.assertTrue(is_stream_url("http://192.168.0.5:8080/video"))
        self.assertFalse(is_stream_url("clip.mp4"))
        self.assertFalse(is_stream_url(0))

    def test_password_is_hidden(self):
        hidden = redact_url("rtsp://admin:Secret123@192.168.1.64:554/Streaming/Channels/101")
        self.assertNotIn("Secret123", hidden)
        self.assertNotIn("admin", hidden)
        self.assertEqual(hidden, "rtsp://***@192.168.1.64:554/Streaming/Channels/101")
        self.assertEqual(redact_url("http://10.0.0.2:8080/video"), "http://10.0.0.2:8080/video")


    def test_query_and_fragment_are_omitted_from_reporting_urls(self):
        self.assertEqual(redact_url("https://10.0.0.2:8080/video?token=secret#private"),
                         "https://10.0.0.2:8080/video")
        self.assertEqual(redact_url("rtsp://a:b@[::1]:554/video?key=secret"),
                         "rtsp://***@[::1]:554/video")


class SnapshotCooldownTests(unittest.TestCase):
    def test_one_snapshot_per_worker_per_cooldown(self):
        memo = {}
        event = lambda track, at: {"track_id": track, "time_seconds": at}
        self.assertTrue(snapshot_due(memo, event("T001", 10)))
        self.assertFalse(snapshot_due(memo, event("T001", 25)))
        self.assertTrue(snapshot_due(memo, event("T002", 25)))
        self.assertTrue(snapshot_due(memo, event("T001", 41)))


class FieldTestScoringTests(unittest.TestCase):
    def test_truth_rule(self):
        self.assertEqual(field_test.expected_status("yes", "yes"), "PPE detected")
        self.assertEqual(field_test.expected_status("no", "yes"), "potential violation")
        self.assertEqual(field_test.expected_status("unclear", "no"), "potential violation")
        self.assertEqual(field_test.expected_status("unclear", "yes"), "review required")

    def test_scores_and_dangerous_errors(self):
        rows = [{"expected": "potential violation", "predicted_status": "potential violation"},
                {"expected": "potential violation", "predicted_status": "PPE detected"},
                {"expected": "potential violation", "predicted_status": "review required"},
                {"expected": "PPE detected", "predicted_status": "PPE detected"},
                {"expected": "PPE detected", "predicted_status": "potential violation"}]
        result = field_test.score_rows(rows, [{"workers_detected": "6", "missed_workers": "1"}])
        self.assertEqual(result["accuracy"], .4)
        self.assertEqual(result["violation_recall"], round(1/3, 4))
        self.assertEqual(result["violation_precision"], .5)
        self.assertEqual(result["violations_shown_green"], 1)
        self.assertEqual(result["worker_detection_recall"], round(6/7, 4))

    def test_scoring_includes_frames_without_worker_rows(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run/"workers.csv").write_text("frame_id,worker_id,predicted_status,true_helmet,true_vest\n")
            (run/"frames.csv").write_text(
                "frame_id,workers_detected,missed_workers,conditions\nF1,0,2,low light\nF2,0,1,clear\n")
            with redirect_stdout(io.StringIO()):
                field_test.score(SimpleNamespace(run=run))
            result = json.loads((run/"score.json").read_text())
            self.assertEqual(result["overall"]["workers_scored"], 0)
            self.assertIsNone(result["overall"]["accuracy"])
            self.assertEqual(result["overall"]["missed_workers"], 3)
            self.assertEqual(result["overall"]["worker_detection_recall"], 0)
            self.assertEqual(result["by_condition"]["low light"]["missed_workers"], 2)
            self.assertEqual(result["by_condition"]["clear"]["worker_detection_recall"], 0)

    def test_label_page_hides_predictions_and_embeds_rows(self):
        import cv2
        with TemporaryDirectory() as folder:
            run, photos = Path(folder)/"run", Path(folder)/"photos"
            run.mkdir(), photos.mkdir()
            cv2.imwrite(str(photos/"site.jpg"), np.full((200, 300, 3), 120, np.uint8))
            (run/"run.json").write_text(json.dumps({"input": str(photos)}))
            (run/"workers.csv").write_text(
                "frame_id,worker_id,bbox_xyxy,predicted_status,true_helmet,true_vest\n"
                "F1,W1,10 20 110 190,potential violation,,\n")
            (run/"frames.csv").write_text("frame_id,source,time_s,workers_detected,conditions,missed_workers\n"
                                          "F1,site.jpg,,1,clear,\n")
            with redirect_stdout(io.StringIO()):
                field_test.label(SimpleNamespace(run=run, input=None))
            page = (run/"label.html").read_text()
            visible = page.split("<script>")[0]
            self.assertNotIn("potential violation", visible)   # model verdict is not shown
            self.assertIn('name="F1|W1|helmet"', visible)
            self.assertIn('name="F1|missed"', visible)
            self.assertIn("data:image/jpeg;base64,", visible)
            self.assertIn('"worker_fields"', page)

    def test_label_page_reports_missing_source(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run/"run.json").write_text(json.dumps({"input": str(run/"missing")}))
            (run/"workers.csv").write_text("frame_id,worker_id,bbox_xyxy\n")
            (run/"frames.csv").write_text("frame_id,source,time_s\nF1,gone.jpg,\n")
            with self.assertRaises(SystemExit):
                field_test.label(SimpleNamespace(run=run, input=None))

    def test_quality_tags(self):
        dark = np.full((360, 640, 3), 20, np.uint8)
        tags = field_test.quality_tags(dark)["tags"]
        self.assertIn("low light", tags)
        self.assertIn("low resolution", tags)
        rng = np.random.default_rng(0)
        sharp = rng.integers(60, 200, (1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(field_test.quality_tags(sharp)["tags"], ["clear"])


if __name__ == "__main__":
    unittest.main()
