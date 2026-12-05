"""Field test on your own (e.g. Pakistani construction-site) photos and videos.

Step 1 - run the model on a folder of real photos/videos:

    python scripts/field_test.py run --input data/field/site-a --output outputs/field/site-a

    * Photos: .jpg .jpeg .png .webp .bmp
    * Videos: .mp4 .mov .avi .mkv .3gp (phone / WhatsApp / CCTV exports);
      one frame is sampled every --every seconds (default 2) so near-identical
      frames are not counted many times.
    * Each frame gets automatic quality tags (low light, overexposed, blurry,
      low resolution) so results can be compared per condition.

  Output folder:
    annotated/        annotated frames (open index.html to browse them)
    workers.csv       one row per detected worker  -> fill true_helmet / true_vest
    frames.csv        one row per frame            -> fill missed_workers
    summary.md        what the model said, per condition

Step 2 - a person opens the annotated images and fills, in workers.csv,
  true_helmet and true_vest with  yes / no / unclear  (unclear = cannot tell
  from the picture), and in frames.csv the number of workers the model missed.

Step 3 - score the model against those human answers:

    python scripts/field_test.py score --run outputs/field/site-a

  Writes score.md / score.json: worker-level accuracy, violation precision and
  recall, confusion matrix, review rate and missed workers, overall and per
  quality condition.

Only use footage you are allowed to record and keep (site permission, workers
informed). Keep field-test data out of training.
"""

import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
from time import perf_counter

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".m4v"}
STATUSES = ("PPE detected", "review required", "potential violation")
ANSWERS = {"yes", "no", "unclear"}


# ---------------------------------------------------------------- quality tags
def quality_tags(frame):
    """Simple, explainable image-quality measurements and tags."""
    import cv2

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(cv2.resize(gray, (640, round(640*height/width))), cv2.CV_64F).var())
    tags = []
    if brightness < 70:
        tags.append("low light")
    if brightness > 190:
        tags.append("overexposed")
    if sharpness < 60:
        tags.append("blurry")
    if min(width, height) < 480:
        tags.append("low resolution")
    return {"width": width, "height": height, "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1), "tags": tags or ["clear"]}


# ---------------------------------------------------------------- inputs
def frames_from(path, every):
    """Yield (frame_label, seconds or None, BGR frame) for a photo or sampled video."""
    import cv2

    if path.suffix.lower() in IMAGE_TYPES:
        frame = cv2.imread(str(path))
        if frame is not None:
            yield path.name, None, frame
        return
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.
        step = max(1, round(fps*every))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                seconds = index/fps
                yield f"{path.name}@{seconds:07.2f}s", round(seconds, 2), frame
            index += 1
    finally:
        capture.release()


def find_inputs(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_TYPES | VIDEO_TYPES)


# ---------------------------------------------------------------- run
def run(args):
    import cv2
    import hashlib
    from ppe_compliance.compliance import assess_detections
    from ppe_compliance.detector import FrameDetector
    from ppe_compliance.rendering import draw_assessment

    inputs = find_inputs(args.input)
    if not inputs:
        raise SystemExit(f"No photos or videos found in {args.input}")
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new folder")
    (args.output/"annotated").mkdir(parents=True)
    pose = None if args.no_auto_visibility else args.pose_weights
    detector = FrameDetector(args.weights, args.confidence, args.image_size, args.device, pose)
    worker_rows, frame_rows, started = [], [], perf_counter()
    for source in inputs:
        for label, seconds, frame in frames_from(source, args.every):
            frame_id = f"F{len(frame_rows)+1:04d}"
            quality = quality_tags(frame)
            _, report = detector.detect(frame, label)
            assessment = assess_detections(report, hashlib.sha256(frame.tobytes()).hexdigest())
            image_name = f"{frame_id}.jpg"
            cv2.imwrite(str(args.output/"annotated"/image_name), draw_assessment(frame, assessment, report["detections"]))
            frame_rows.append({"frame_id": frame_id, "source": str(source.relative_to(args.input)), "time_s": seconds,
                               "annotated": f"annotated/{image_name}", "workers_detected": len(assessment["workers"]),
                               **{k: quality[k] for k in ("width", "height", "brightness", "sharpness")},
                               "conditions": "; ".join(quality["tags"]), "missed_workers": ""})
            for worker in assessment["workers"]:
                worker_rows.append({
                    "frame_id": frame_id, "worker_id": worker["worker_id"],
                    "bbox_xyxy": " ".join(str(round(v)) for v in worker["bbox_xyxy"]),
                    "predicted_status": worker["status"],
                    "helmet": worker["helmet"]["state"], "vest": worker["vest"]["state"],
                    "head_visible": worker["helmet"].get("region_visible"),
                    "torso_visible": worker["vest"].get("region_visible"),
                    "reasons": " | ".join(worker["reasons"]), "conditions": "; ".join(quality["tags"]),
                    "true_helmet": "", "true_vest": "", "notes": ""})
            print(f"{frame_id} {label}: {len(assessment['workers'])} workers "
                  f"{dict(Counter(w['status'] for w in assessment['workers']))} [{', '.join(quality['tags'])}]", flush=True)
    elapsed = perf_counter()-started
    write_csv(args.output/"workers.csv", worker_rows, list(worker_rows[0]) if worker_rows else
              ["frame_id", "worker_id", "predicted_status", "true_helmet", "true_vest", "notes"])
    write_csv(args.output/"frames.csv", frame_rows, list(frame_rows[0]))
    meta = {"input": str(args.input), "files": len(inputs), "frames": len(frame_rows), "workers": len(worker_rows),
            "weights": args.weights, "pose_weights": pose, "image_size": args.image_size,
            "confidence": args.confidence, "video_sample_every_seconds": args.every,
            "seconds": round(elapsed, 1), "frames_per_second": round(len(frame_rows)/elapsed, 2) if elapsed else None}
    (args.output/"run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_index(args.output, frame_rows, worker_rows)
    write_run_summary(args.output, meta, frame_rows, worker_rows)
    print(f"\nSaved {args.output}. Next: open index.html, fill workers.csv (true_helmet/true_vest) "
          f"and frames.csv (missed_workers), then run:  python scripts/field_test.py score --run {args.output}")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_index(folder, frames, workers):
    by_frame = defaultdict(list)
    for row in workers:
        by_frame[row["frame_id"]].append(row)
    colour = {"PPE detected": "#2e9e4f", "review required": "#d99a00", "potential violation": "#d33"}
    cards = []
    for frame in frames:
        items = "".join(f'<li style="color:{colour[w["predicted_status"]]}"><b>{w["worker_id"]}</b> '
                        f'{html.escape(w["predicted_status"])}</li>' for w in by_frame[frame["frame_id"]])
        cards.append(f'<figure><a href="{frame["annotated"]}"><img src="{frame["annotated"]}" loading="lazy"></a>'
                     f'<figcaption><b>{frame["frame_id"]}</b> {html.escape(frame["source"])}'
                     f'{" @ "+str(frame["time_s"])+"s" if frame["time_s"] is not None else ""}<br>'
                     f'<small>{html.escape(frame["conditions"])}</small><ul>{items}</ul></figcaption></figure>')
    (folder/"index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>PPE field test</title><style>body{font-family:sans-serif;margin:16px}"
        "main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px}figure{margin:0;border:1px solid #ccc;"
        "padding:8px;border-radius:6px}img{width:100%}ul{margin:4px 0;padding-left:18px}</style>"
        "<h1>PPE field test</h1><p>Fill <code>workers.csv</code> (true_helmet / true_vest: yes, no, unclear) "
        "and <code>frames.csv</code> (missed_workers) using these images.</p><main>" + "".join(cards) + "</main>",
        encoding="utf-8")


def write_run_summary(folder, meta, frames, workers):
    lines = [f"# Field test run", "", f"{meta['files']} files, {meta['frames']} frames, {meta['workers']} workers, "
             f"{meta['frames_per_second']} frames/s on {meta.get('device', 'this computer')}.", "",
             "| Condition | Frames | Workers | PPE detected | Review | Violation |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    tags = sorted({t for f in frames for t in f["conditions"].split("; ")})
    for tag in ["all", *tags]:
        frame_ids = {f["frame_id"] for f in frames if tag == "all" or tag in f["conditions"].split("; ")}
        rows = [w for w in workers if w["frame_id"] in frame_ids]
        counts = Counter(w["predicted_status"] for w in rows)
        lines.append(f"| {tag} | {len(frame_ids)} | {len(rows)} | {counts['PPE detected']} | "
                     f"{counts['review required']} | {counts['potential violation']} |")
    lines += ["", "These are model outputs only. Fill workers.csv/frames.csv and run `score` to measure accuracy."]
    (folder/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


# ---------------------------------------------------------------- score
def expected_status(helmet, vest):
    """Human truth -> the status a perfect system would give."""
    if "no" in (helmet, vest):
        return "potential violation"
    if helmet == vest == "yes":
        return "PPE detected"
    return "review required"   # at least one item cannot be judged from the picture


def ratio(a, b):
    return round(a/b, 4) if b else None


def score_rows(rows, missed):
    confusion = {e: Counter() for e in STATUSES}
    for row in rows:
        confusion[row["expected"]][row["predicted_status"]] += 1
    total = len(rows)
    correct = sum(r["expected"] == r["predicted_status"] for r in rows)
    tp = confusion["potential violation"]["potential violation"]
    fp = sum(confusion[e]["potential violation"] for e in STATUSES if e != "potential violation")
    fn = sum(confusion["potential violation"][p] for p in STATUSES if p != "potential violation")
    dangerous = confusion["potential violation"]["PPE detected"]
    return {"workers_scored": total, "accuracy": ratio(correct, total),
            "violation_precision": ratio(tp, tp+fp), "violation_recall": ratio(tp, tp+fn),
            "violations_shown_green": dangerous,
            "review_rate": ratio(sum(r["predicted_status"] == "review required" for r in rows), total),
            "missed_workers": missed, "worker_detection_recall": ratio(total, total+missed),
            "confusion_expected_by_predicted": {e: dict(confusion[e]) for e in STATUSES}}


def score(args):
    workers = list(csv.DictReader((args.run/"workers.csv").open(encoding="utf-8")))
    frames = list(csv.DictReader((args.run/"frames.csv").open(encoding="utf-8")))
    rows, skipped = [], 0
    for row in workers:
        helmet, vest = row["true_helmet"].strip().lower(), row["true_vest"].strip().lower()
        if not helmet and not vest:
            skipped += 1
            continue
        if helmet not in ANSWERS or vest not in ANSWERS:
            raise SystemExit(f"{row['frame_id']} {row['worker_id']}: true_helmet/true_vest must be yes, no or unclear")
        rows.append({**row, "expected": expected_status(helmet, vest)})
    if not rows:
        raise SystemExit("No labelled workers yet: fill true_helmet and true_vest in workers.csv")
    labelled = {r["frame_id"] for r in rows}
    missed_by_frame = {f["frame_id"]: int(f["missed_workers"] or 0) for f in frames}
    result = {"labelled_workers": len(rows), "unlabelled_workers_skipped": skipped,
              "overall": score_rows(rows, sum(missed_by_frame.get(f, 0) for f in labelled)), "by_condition": {}}
    conditions = {f["frame_id"]: f["conditions"].split("; ") for f in frames}
    for tag in sorted({t for tags in conditions.values() for t in tags}):
        subset = [r for r in rows if tag in conditions[r["frame_id"]]]
        if subset:
            frame_ids = {r["frame_id"] for r in subset}
            result["by_condition"][tag] = score_rows(subset, sum(missed_by_frame.get(f, 0) for f in frame_ids))
    (args.run/"score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pct = lambda v: "—" if v is None else f"{v:.1%}"
    lines = ["# Field test score", "", f"{len(rows)} human-labelled workers ({skipped} unlabelled skipped).", "",
             "| Condition | Workers | Accuracy | Violation precision | Violation recall | Violations shown green | Review rate | Missed workers |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in [("all", result["overall"]), *result["by_condition"].items()]:
        lines.append(f"| {name} | {m['workers_scored']} | {pct(m['accuracy'])} | {pct(m['violation_precision'])} | "
                     f"{pct(m['violation_recall'])} | {m['violations_shown_green']} | {pct(m['review_rate'])} | {m['missed_workers']} |")
    lines += ["", "## Confusion matrix (rows = human truth, columns = system)", "",
              "| Truth \\ System | " + " | ".join(STATUSES) + " |", "| --- |" + " ---: |"*len(STATUSES)]
    for expected, counts in result["overall"]["confusion_expected_by_predicted"].items():
        lines.append(f"| {expected} | " + " | ".join(str(counts.get(p, 0)) for p in STATUSES) + " |")
    lines += ["", "*Violations shown green* is the most dangerous error: a worker missing PPE marked as safe.",
              "Truth rule: any item 'no' -> violation; both 'yes' -> PPE detected; otherwise review required."]
    (args.run/"score.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Run the model on a folder of photos/videos")
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--weights", default="models/best.pt")
    run_parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    run_parser.add_argument("--no-auto-visibility", action="store_true", help="Use the original rules (no pose model)")
    run_parser.add_argument("--image-size", type=int, default=640)
    run_parser.add_argument("--confidence", type=float, default=.25)
    run_parser.add_argument("--device", default="cpu")
    run_parser.add_argument("--every", type=float, default=2., help="Seconds between sampled video frames")
    score_parser = commands.add_parser("score", help="Score a run after filling workers.csv / frames.csv")
    score_parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run(args) if args.command == "run" else score(args)


if __name__ == "__main__":
    main()
