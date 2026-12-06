"""Worker-level violation experiment: original rules vs. pose-aware visibility.

Uses the *source* Construction-PPE labels (12 classes) of a split the model was
not trained on. Besides person/helmet/vest, the source has ``no_helmet`` and
``no_vest`` boxes, which give ground truth for "this worker is missing PPE".

Ground truth per annotated person and item (helmet, vest):
  * missing  - a no_helmet/no_vest box centred in the person's head/torso band
  * present  - a helmet/vest box centred there
  * unknown  - neither or both (skipped for that item)

For every ground-truth worker matched to a predicted worker (IoU >= 0.5), the
prediction for each item is one of: ok (PPE matched), violation, review.
Both rule sets are evaluated on the same detections, so only the rules differ.

Example:
  python scripts/evaluate_violations.py --source data/raw/construction-ppe \
      --weights models/best.pt --output outputs/violation-eval
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import yaml

from ppe_compliance.association import iou
from ppe_compliance.compliance import assess_detections
from ppe_compliance.detector import FrameDetector

BANDS = {"helmet": (0.0, 0.35), "vest": (0.15, 0.75)}
NEAR_HEIGHT = 80   # px at model input; the association rules send smaller workers to review
POSITIVE = {"helmet": "helmet", "vest": "vest"}
NEGATIVE = {"helmet": "no_helmet", "vest": "no_vest"}


def load_names(root):
    for path in [*root.rglob("*.yaml"), *root.rglob("*.yml")]:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "names" in data:
            names = data["names"]
            names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
            return {k: v.casefold() for k, v in names.items()}, path.parent
    raise SystemExit("No dataset YAML with class names found under --source")


def read_labels(path, names, width, height):
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        boxes.append((names.get(cls, str(cls)), [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height]))
    return boxes


def ground_truth(boxes):
    people = [box for name, box in boxes if name == "person"]
    workers = []
    for person in people:
        top, height = person[1], person[3]-person[1]
        truth = {}
        for kind, (start, end) in BANDS.items():
            def inside(box):
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                return person[0] <= cx <= person[2] and top+start*height <= cy <= top+end*height
            has = any(name == POSITIVE[kind] and inside(box) for name, box in boxes)
            missing = any(name == NEGATIVE[kind] and inside(box) for name, box in boxes)
            truth[kind] = "present" if has and not missing else "missing" if missing and not has else "unknown"
        workers.append({"bbox_xyxy": person, **truth})
    return workers


def size_bucket(box, width, height, image_size=640):
    """'near' if the worker is at least NEAR_HEIGHT px tall at model-input scale, else 'far'."""
    return "near" if (box[3]-box[1])*image_size/max(width, height) >= NEAR_HEIGHT else "far"


def outcome(worker, kind):
    if worker[kind]["state"] == "matched":
        return "ok"
    if worker["status"] == "potential violation" and any(r.startswith(f"no {kind} detected") or
                                                        r.startswith(f"{kind} not confirmed") for r in worker["reasons"]):
        return "violation"
    return "review"


def match(truth, predicted, threshold=.5):
    pairs = sorted(((iou(t["bbox_xyxy"], p["bbox_xyxy"]), ti, pi) for ti, t in enumerate(truth)
                    for pi, p in enumerate(predicted)), reverse=True)
    used_t, used_p, result = set(), set(), {}
    for overlap, ti, pi in pairs:
        if overlap < threshold:
            break
        if ti not in used_t and pi not in used_p:
            used_t.add(ti); used_p.add(pi); result[ti] = pi
    return result


def summarize(counts):
    table = {}
    for kind in ("helmet", "vest"):
        missing, present = counts[(kind, "missing")], counts[(kind, "present")]
        n_missing, n_present = sum(missing.values()), sum(present.values())
        tp, fp = missing["violation"], present["violation"]
        table[kind] = {
            "gt_missing_workers": n_missing, "gt_present_workers": n_present,
            "violation_recall": tp/n_missing if n_missing else None,
            "violation_precision": tp/(tp+fp) if tp+fp else None,
            "missing_sent_to_review": missing["review"]/n_missing if n_missing else None,
            "missing_wrongly_ok": missing["ok"]/n_missing if n_missing else None,
            "missing_worker_not_detected": missing["missed"]/n_missing if n_missing else None,
            "present_correctly_ok": present["ok"]/n_present if n_present else None,
            "present_false_violation": fp/n_present if n_present else None,
            "raw_counts": {"missing": dict(missing), "present": dict(present)}}
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Extracted Construction-PPE root (12-class labels)")
    parser.add_argument("--split", default="val")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N images (quick check)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names, root = load_names(args.source.resolve())
    if not {"person", "no_helmet", "no_vest"} <= set(names.values()):
        parser.error(f"Source labels need person/no_helmet/no_vest classes, found {sorted(names.values())}")
    images = sorted(p for p in (root/"images"/args.split).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    images = images[:args.limit] if args.limit else images
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    detector = FrameDetector(args.weights, args.confidence, args.image_size, args.device, args.pose_weights)
    modes = ("original_rules", "pose_aware")
    buckets = ("all", "near", "far")
    counts = {mode: {b: {(k, s): Counter() for k in BANDS for s in ("missing", "present")} for b in buckets}
              for mode in modes}
    started, rows = perf_counter(), []
    for index, image_path in enumerate(images, 1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        truth = ground_truth(read_labels(root/"labels"/args.split/(image_path.stem+".txt"), names, width, height))
        _, report = detector.detect(frame, str(image_path))
        baseline = {key: value for key, value in report.items() if key not in {"poses", "pose_weights"}}
        results = {"original_rules": assess_detections(baseline, "x"*64),
                   "pose_aware": assess_detections(report, "x"*64)}
        row = {"image": image_path.name, "gt_workers": len(truth)}
        for mode, assessment in results.items():
            pairs = match(truth, assessment["workers"])
            for ti, worker in enumerate(truth):
                for kind in BANDS:
                    if worker[kind] == "unknown":
                        continue
                    value = outcome(assessment["workers"][pairs[ti]], kind) if ti in pairs else "missed"
                    for bucket in ("all", size_bucket(worker["bbox_xyxy"], width, height, args.image_size)):
                        counts[mode][bucket][(kind, worker[kind])][value] += 1
            row[mode] = dict(assessment["summary"])
        rows.append(row)
        if index % 25 == 0:
            print(f"{index}/{len(images)} images", flush=True)
    elapsed = perf_counter()-started
    result = {"split": args.split, "images": len(rows), "weights": args.weights, "pose_weights": args.pose_weights,
              "image_size": args.image_size, "confidence": args.confidence, "seconds": round(elapsed, 2),
              "ground_truth_rule": "no_helmet/no_vest (missing) or helmet/vest (present) box centred in the "
                                   "person's head band (top 35%) / torso band (15-75%); conflicting or absent -> skipped",
              "near_worker_definition": f">= {NEAR_HEIGHT} px tall at model input (image_size {args.image_size})",
              "results": {mode: {b: summarize(counts[mode][b]) for b in buckets} for mode in modes}}
    args.output.mkdir(parents=True)
    (args.output/"violation-metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output/"per-image.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    pct = lambda v: "—" if v is None else f"{v:.1%}"
    lines = ["| Workers | Rules | Item | GT missing | Violation recall | Violation precision | Missing → review | Missing → green | Present → false violation |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for bucket in buckets:
        for mode in modes:
            for kind, m in result["results"][mode][bucket].items():
                lines.append(f"| {bucket} | {mode} | {kind} | {m['gt_missing_workers']} | {pct(m['violation_recall'])} | "
                             f"{pct(m['violation_precision'])} | {pct(m['missing_sent_to_review'])} | "
                             f"{pct(m['missing_wrongly_ok'])} | {pct(m['present_false_violation'])} |")
    lines += ["", f"near = worker at least {NEAR_HEIGHT} px tall at model input; far workers are sent to review by design."]
    (args.output/"violation-metrics.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
