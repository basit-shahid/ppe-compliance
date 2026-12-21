"""Local inspection reports derived from the same evidence as the dashboard."""
import json
import warnings
from pathlib import Path


def equipment(worker):
    """Only flag an unmatched item when its own region was visible."""
    result = []
    for item in ("helmet", "vest"):
        evidence = worker.get(item) or {}
        state = evidence.get("state", "unknown")
        if (worker["status"] == "potential violation" and state == "not_detected"
                and evidence.get("region_visible") is True):
            state = "flagged"
        result.append(state.replace("_", " ").capitalize())
    return result


def inspection(run: Path, data: dict):
    photo = "workers" in data
    counts = data["summary"] if photo else data.get("worker_observations", {})
    metrics = {"Inspection": run.name}
    rows = []
    if photo:
        metrics["Workers"] = len(data["workers"])
        headers = ["Worker", "Status", "Helmet", "Vest", "Reason"]
        for worker in data["workers"]:
            rows.append([worker["worker_id"], worker["status"], *equipment(worker),
                         " | ".join(worker.get("reasons", []))])
    else:
        metrics.update({"Frames analyzed": data.get("processed_frames", 0),
                        "Processing seconds": round(data.get("total_wall_seconds", 0), 2),
                        "Stop reason": data.get("stop_reason", "Unknown"),
                        "Worker observations": sum(counts.values())})
    if data.get("steady_assessment_fps") is not None:
        metrics["Analyzed FPS after startup"] = round(data["steady_assessment_fps"], 2)
        metrics["Frames with detected people after startup"] = data["worker_frame_intervals"]
    if data.get("mode") == "latest-frame" and data.get("tracking_enabled"):
        metrics["Frames too late for tracking"] = data["tracking_skipped_stale_results"]
    metrics.update({"PPE detected": counts.get("PPE detected", 0),
                    "Review required": counts.get("review required", 0),
                    "Potential violations": counts.get("potential violation", 0)})
    if not photo:
        log = run / "events.jsonl"
        if not data.get("tracking_enabled", log.is_file()) or not log.is_file():
            unavailable = "Unavailable"
            metrics.update(dict.fromkeys(["Tracks", "Flagged episodes", "Helmet flags", "Vest flags"], unavailable))
            return metrics, ["Metric", "Value"], [list(pair) for pair in metrics.items()]
        headers = ["Seconds", "Track", "Status", "Helmet", "Vest", "Snapshot", "Event ID"]
        tracks = 0
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["type"] == "track_started":
                    tracks += 1
                if event["type"] == "status_changed" and event["status"] == "potential violation":
                    rows.append([event["time_seconds"], event["track_id"], event["status"],
                                 event.get("helmet", "Unknown"), event.get("vest", "Unknown"),
                                 event.get("snapshot") or "", event["event_id"]])
        metrics["Tracks"] = tracks
        metrics["Flagged episodes"] = len(rows)
    for item in ("Helmet", "Vest"):
        column = headers.index(item)
        values = [row[column] for row in rows]
        metrics[item + " flags"] = "Unavailable" if "Unknown" in values else values.count("Flagged")
    return metrics, headers, rows


def save_inspection(run, data):
    # A spreadsheet export failure must leave the primary evidence accessible.
    try:
        from .spreadsheet import write_reports
        write_reports(run, *inspection(run, data))
    except (ImportError, OSError, ValueError, KeyError) as error:
        warnings.warn(f"Could not export inspection spreadsheets: {error}", RuntimeWarning)
