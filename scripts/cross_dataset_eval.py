"""Cross-dataset evaluation: test the PPE detector on a *different* public dataset.

The proposal lists cross-dataset evaluation as a project focus. This script takes
any YOLO-format export (for example Roboflow "Construction Site Safety" v27,
downloaded by you from Roboflow Universe in "YOLOv8" format), remaps its class
names to this project's person/helmet/vest IDs, drops every other class, and
runs Ultralytics validation on one split. The source export is never modified.

Example (Roboflow v27 uses Person / Hardhat / Safety Vest):
  python scripts/cross_dataset_eval.py --source data/raw/css-v27 --split test \
      --map "Person=person" --map "Hardhat=helmet" --map "Safety Vest=vest" \
      --weights models/best.pt --output outputs/cross-dataset/css-v27-test
"""

import argparse
import json
from pathlib import Path
import shutil

import yaml

TARGETS = {"person": 0, "helmet": 1, "vest": 2}


def parse_map(values):
    mapping = {}
    for value in values:
        source, _, target = value.partition("=")
        if target.strip().lower() not in TARGETS or not source.strip():
            raise SystemExit(f"Bad --map {value!r}; use 'SourceName=person|helmet|vest'")
        mapping[source.strip().casefold()] = TARGETS[target.strip().lower()]
    return mapping


def find_yaml(root):
    for path in [*root.rglob("data.yaml"), *root.rglob("*.yaml")]:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "names" in data:
            return path, data
    raise SystemExit(f"No YOLO data YAML with names under {root}")


def split_dirs(root, split):
    """Support both images/<split> and <split>/images layouts (Roboflow uses the latter)."""
    aliases = {"val": ("val", "valid"), "valid": ("valid", "val")}.get(split, (split,))
    for name in aliases:
        for images, labels in ((root/"images"/name, root/"labels"/name), (root/name/"images", root/name/"labels")):
            if images.is_dir():
                return images, labels
    raise SystemExit(f"Split {split!r} not found under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--map", action="append", required=True, help="SourceClass=person|helmet|vest (repeat)")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    mapping = parse_map(args.map)
    config, data = find_yaml(args.source.resolve())
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    remap = {cid: mapping[name.casefold()] for cid, name in names.items() if name.casefold() in mapping}
    missing = set(mapping) - {name.casefold() for name in names.values()}
    if missing:
        parser.error(f"Classes not in source names {sorted(names.values())}: {sorted(missing)}")
    images, labels = split_dirs(config.parent, args.split)

    work = args.output/"remapped"
    (work/"images"/"test").mkdir(parents=True)
    (work/"labels"/"test").mkdir(parents=True)
    counts, image_count = {k: 0 for k in TARGETS}, 0
    for image in sorted(images.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        image_count += 1
        shutil.copy2(image, work/"images"/"test"/image.name)
        rows = []
        label = labels/(image.stem+".txt")
        if label.is_file():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) in remap:
                    target = remap[int(parts[0])]
                    rows.append(" ".join([str(target), *parts[1:]]))
                    counts[{v: k for k, v in TARGETS.items()}[target]] += 1
        (work/"labels"/"test"/(image.stem+".txt")).write_text("\n".join(rows)+("\n" if rows else ""), encoding="utf-8")
    dataset = {"path": str(work.resolve()), "train": "images/test", "val": "images/test",
               "names": {v: k for k, v in TARGETS.items()}}
    (work/"dataset.yaml").write_text(yaml.safe_dump(dataset), encoding="utf-8")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(data=str(work/"dataset.yaml"), split="val", imgsz=args.image_size, device=args.device,
                        project=str(args.output.resolve()), name="ultralytics-val", plots=True, verbose=False)
    per_class = []
    class_rows = {class_id: row for row, class_id in enumerate(metrics.box.ap_class_index)}
    for index, name in metrics.names.items():
        p, r, ap50, ap = metrics.box.class_result(class_rows[index]) if index in class_rows else (None,)*4
        per_class.append({"class": name, "precision": p, "recall": r, "mAP50": ap50, "mAP50_95": ap,
                          "f1": 2*p*r/(p+r) if p and r else None})
    result = {"source": str(args.source), "split": args.split, "images": image_count, "boxes": counts,
              "class_map": args.map, "weights": args.weights, "image_size": args.image_size,
              "aggregate": {"precision": metrics.box.mp, "recall": metrics.box.mr,
                            "mAP50": metrics.box.map50, "mAP50_95": metrics.box.map},
              "per_class": per_class,
              "note": "Cross-dataset result: different photographers, annotators and label conventions. "
                      "A drop versus in-domain validation measures domain shift, not a bug."}
    (args.output/"cross-dataset-metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
