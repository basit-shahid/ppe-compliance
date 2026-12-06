"""Robustness benchmark for local (e.g. Pakistani) construction-site conditions.

Public PPE datasets are mostly sharp, well-lit photos. Real local footage is
often from low-cost DVR/CCTV cameras, phone videos forwarded over WhatsApp,
dusty air, harsh midday sun, dim sheds and shaky hand-held recording.

This script makes degraded copies of the validation images, each copy imitating
one such condition, and measures on every copy:

  1. detector accuracy (precision, recall, mAP per class) with Ultralytics val;
  2. optionally (--violations) worker-level violation recall of the original
     and pose-aware rules, using the source no_helmet/no_vest labels.

The *drop* from "clean" shows which conditions hurt most and where more local
training data or a better camera setup is needed. Degradations are simulated:
they complement, not replace, a test on real local footage (field_test.py).

Example:
  python scripts/site_conditions_benchmark.py --dataset data/processed/ppe-three-class \
      --weights models/best.pt --output outputs/site-conditions
  # add: --violations --source data/raw/construction-ppe   (slower, uses pose model)
"""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml


# ----------------------------------------------------------------- conditions
def resize_short(image, short):
    h, w = image.shape[:2]
    scale = short/min(h, w)
    return cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else image


def jpeg(image, quality):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def noise(image, sigma, rng):
    return np.clip(image.astype(np.float32)+rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def gamma(image, value):
    table = ((np.arange(256)/255.)**value*255).astype(np.uint8)
    return cv2.LUT(image, table)


def low_cost_cctv(image, rng):
    """Old 720p/D1 DVR channel: low resolution, heavy compression, slight noise."""
    h, w = image.shape[:2]
    small = resize_short(image, 360)
    return cv2.resize(jpeg(noise(small, 6, rng), 35), (w, h), interpolation=cv2.INTER_LINEAR)


def whatsapp_forward(image, rng):
    """Phone photo forwarded on WhatsApp twice: 1600 px cap, strong JPEG, re-compressed."""
    return jpeg(jpeg(resize_short(image, 900), 45), 40)


def dust_haze(image, rng):
    """Dusty site air: washed-out contrast with a brown-yellow veil and softness."""
    veil = np.zeros_like(image)
    veil[:] = (150, 180, 200)   # BGR dusty tan
    hazy = cv2.addWeighted(image, .55, veil, .45, 0)
    return cv2.GaussianBlur(hazy, (5, 5), 0)


def harsh_sun(image, rng):
    """Midday sun: overexposed highlights and hard contrast."""
    return np.clip(image.astype(np.float32)*1.45+35, 0, 255).astype(np.uint8)


def low_light(image, rng):
    """Dim shed / evening shift: dark, noisy (cameras raise gain)."""
    return noise(gamma(image, 2.4), 12, rng)


def motion_blur(image, rng):
    """Hand-held phone video or a moving worker."""
    kernel = np.zeros((15, 15), np.float32)
    kernel[7, :] = 1/15
    return cv2.filter2D(image, -1, kernel)


def night_cctv(image, rng):
    """Night-time CCTV without IR: dark, grainy, low resolution, grey."""
    grey = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return low_cost_cctv(noise(gamma(grey, 2.0), 15, rng), rng)


def typical_local_site(image, rng):
    """Combined: low-cost CCTV + dust + some sun glare. A realistic worst-average case."""
    return low_cost_cctv(harsh_sun(dust_haze(image, rng), rng) if rng.random() < .5 else dust_haze(image, rng), rng)


CONDITIONS = {
    "clean": lambda image, rng: image,
    "low_cost_cctv": low_cost_cctv,
    "whatsapp_forward": whatsapp_forward,
    "dust_haze": dust_haze,
    "harsh_sun": harsh_sun,
    "low_light": low_light,
    "motion_blur": motion_blur,
    "night_cctv": night_cctv,
    "typical_local_site": typical_local_site,
}

DESCRIPTIONS = {
    "clean": "Original validation images",
    "low_cost_cctv": "360p DVR channel, JPEG q35, sensor noise, upscaled back",
    "whatsapp_forward": "900 px phone photo, compressed twice (q45, q40)",
    "dust_haze": "45% dusty tan veil + softening",
    "harsh_sun": "Overexposed highlights, hard contrast",
    "low_light": "Dark (gamma 2.4) with gain noise",
    "motion_blur": "15 px horizontal motion blur",
    "night_cctv": "Grey, dark, grainy, 360p CCTV",
    "typical_local_site": "CCTV + dust (+ sun glare on half the images)",
}


# ----------------------------------------------------------------- benchmark
def build_copy(dataset, condition, output, seed):
    """Degraded copy of the validation split with the same labels."""
    source = yaml.safe_load((dataset/"dataset.yaml").read_text(encoding="utf-8"))
    root = Path(source["path"])
    images, labels = root/source["val"], root/source["val"].replace("images", "labels")
    target = output/"data"/condition
    (target/"images"/"val").mkdir(parents=True)
    shutil.copytree(labels, target/"labels"/"val")
    rng = np.random.default_rng(seed)
    for path in sorted(images.iterdir()):
        image = cv2.imread(str(path))
        if image is None:
            continue
        cv2.imwrite(str(target/"images"/"val"/(path.stem+".jpg")), CONDITIONS[condition](image, rng),
                    [cv2.IMWRITE_JPEG_QUALITY, 97])
    config = {"path": str(target.resolve()), "train": "images/val", "val": "images/val", "names": source["names"]}
    (target/"dataset.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return target


def detector_metrics(weights, data_yaml, image_size, device, output, condition):
    from ultralytics import YOLO

    metrics = YOLO(weights).val(data=str(data_yaml), split="val", imgsz=image_size, device=device, plots=False,
                                verbose=False, project=str((output/"ultralytics").resolve()), name=condition)
    per_class = {}
    for i, class_index in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        per_class[metrics.names[int(class_index)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                                       "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    return {"precision": round(float(metrics.box.mp), 4), "recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4), "mAP50_95": round(float(metrics.box.map), 4),
            "per_class": per_class}


def violation_metrics(detector, condition, source, limit, seed):
    """Worker-level violation recall on degraded raw validation images (see evaluate_violations.py)."""
    import importlib.util
    from collections import Counter
    from ppe_compliance.compliance import assess_detections

    spec = importlib.util.spec_from_file_location("ev", Path(__file__).with_name("evaluate_violations.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    names, root = ev.load_names(source.resolve())
    paths = sorted(p for p in (root/"images"/"val").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    paths = paths[:limit] if limit else paths
    rng = np.random.default_rng(seed)
    counts = {mode: {(k, s): Counter() for k in ev.BANDS for s in ("missing", "present")}
              for mode in ("original_rules", "pose_aware")}
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        frame = CONDITIONS[condition](frame, rng)
        h, w = frame.shape[:2]
        truth = ev.ground_truth(ev.read_labels(root/"labels"/"val"/(path.stem+".txt"), names, w, h))
        _, report = detector.detect(frame, path.name)
        baseline = {k: v for k, v in report.items() if k not in {"poses", "pose_weights"}}
        for mode, assessment in (("original_rules", assess_detections(baseline, "x"*64)),
                                 ("pose_aware", assess_detections(report, "x"*64))):
            pairs = ev.match(truth, assessment["workers"])
            for ti, worker in enumerate(truth):
                for kind in ev.BANDS:
                    if worker[kind] != "unknown" and ev.size_bucket(worker["bbox_xyxy"], w, h, detector.image_size) == "near":
                        value = ev.outcome(assessment["workers"][pairs[ti]], kind) if ti in pairs else "missed"
                        counts[mode][(kind, worker[kind])][value] += 1
    return {mode: ev.summarize(counts[mode]) for mode in counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ppe-three-class"))
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--violations", action="store_true", help="Also measure worker-level violation recall")
    parser.add_argument("--source", type=Path, default=Path("data/raw/construction-ppe"),
                        help="12-class source with no_helmet/no_vest labels (for --violations)")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--limit", type=int, help="With --violations: only the first N images per condition")
    parser.add_argument("--keep-images", action="store_true", help="Keep degraded image copies for inspection")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new folder")
    args.output.mkdir(parents=True)
    detector = None
    if args.violations:
        from ppe_compliance.detector import FrameDetector
        detector = FrameDetector(args.weights, .25, args.image_size, args.device, args.pose_weights)
    results = {}
    for condition in args.conditions:
        print(f"== {condition}: {DESCRIPTIONS[condition]}", flush=True)
        copy = build_copy(args.dataset, condition, args.output, args.seed)
        results[condition] = {"description": DESCRIPTIONS[condition],
                              "detector": detector_metrics(args.weights, copy/"dataset.yaml", args.image_size,
                                                           args.device, args.output, condition)}
        if detector:
            results[condition]["violations"] = violation_metrics(detector, condition, args.source, args.limit, args.seed)
        print(json.dumps(results[condition]["detector"], indent=None)[:300], flush=True)
        if not args.keep_images:
            shutil.rmtree(copy/"images")
        (args.output/"site-conditions.json").write_text(json.dumps(
            {"weights": args.weights, "image_size": args.image_size, "seed": args.seed, "results": results},
            indent=2), encoding="utf-8")
    write_report(args.output, results)


def write_report(output, results):
    pct = lambda v: "—" if v is None else f"{v:.1%}"
    clean = results.get("clean", {}).get("detector", {})
    lines = ["# Site-condition robustness", "",
             "| Condition | What it imitates | mAP50 | Change vs clean | Person recall | Helmet recall | Vest recall |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, result in results.items():
        d = result["detector"]
        change = f"{(d['mAP50']-clean['mAP50'])*100:+.1f} pts" if clean and name != "clean" else ""
        recall = lambda c: pct(d["per_class"].get(c, {}).get("recall"))
        lines.append(f"| {name} | {result['description']} | {pct(d['mAP50'])} | {change} | "
                     f"{recall('person')} | {recall('helmet')} | {recall('vest')} |")
    if any("violations" in r for r in results.values()):
        lines += ["", "## Violation recall for near workers (>= 80 px tall; far workers go to review by design)", "",
                  "| Condition | Original rules helmet | Pose-aware helmet | Original rules vest | Pose-aware vest | Pose-aware false helmet violations |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, result in results.items():
            v = result.get("violations")
            if v:
                o, p = v["original_rules"], v["pose_aware"]
                lines.append(f"| {name} | {pct(o['helmet']['violation_recall'])} | {pct(p['helmet']['violation_recall'])} | "
                             f"{pct(o['vest']['violation_recall'])} | {pct(p['vest']['violation_recall'])} | "
                             f"{pct(p['helmet']['present_false_violation'])} |")
    lines += ["", "Simulated degradations of the Construction-PPE validation split. Use field_test.py on real local "
              "footage to confirm these trends."]
    (output/"site-conditions.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
