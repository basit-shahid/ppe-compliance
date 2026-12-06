"""Worker-level evidence policy; no absence claim from missed detections alone."""

from collections import Counter
from dataclasses import asdict
import math

from ppe_compliance.association import AssociationRules, associate_ppe


def visibility_template(workers, source_sha256):
    return {"source_sha256": source_sha256,
            "instructions": "Human review only: set visibility to true only if that body region is clearly visible. Null means unknown. Do not infer visibility from missing detections.",
            "workers": {w["worker_id"]: {"bbox_xyxy": w["bbox_xyxy"], "head_visible": None,
                                        "torso_visible": None} for w in workers}}


def _validate_visibility(visibility, workers, source_sha256):
    if visibility is None:
        return {}
    if not isinstance(visibility, dict) or visibility.get("source_sha256") != source_sha256:
        raise ValueError("Visibility file must match the exact source image SHA-256")
    entries = visibility.get("workers")
    if not isinstance(entries, dict):
        raise ValueError("Visibility file must contain a workers object")
    known = {w["worker_id"]: w for w in workers}
    if set(entries) - set(known):
        raise ValueError("Visibility file contains unknown worker IDs; regenerate the template")
    for worker_id, entry in entries.items():
        if not isinstance(entry, dict) or set(entry) != {"bbox_xyxy", "head_visible", "torso_visible"}:
            raise ValueError(f"Invalid visibility fields for {worker_id}")
        box = entry["bbox_xyxy"]
        if not isinstance(box, list) or len(box) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box
        ) or any(abs(a-b) > 2 for a, b in zip(box, known[worker_id]["bbox_xyxy"])):
            raise ValueError(f"Visibility box for {worker_id} does not match current detections; regenerate the template")
        if any(entry[key] is not None and type(entry[key]) is not bool for key in ("head_visible", "torso_visible")):
            raise ValueError(f"Visibility values for {worker_id} must be true, false or null")
    return entries


def assess_detections(report, source_sha256, rules=None, visibility=None, pose_rules=None):
    """Assess detections without I/O.

    Optional ``visibility`` is explicit human input. When the detector report
    also carries pose keypoints (``report["poses"]``), head/torso visibility is
    decided automatically; a human value, when supplied, always takes priority.
    """
    rules = rules or AssociationRules()
    names = {name.casefold() for name in report["model_classes"].values()}
    if not {"person", "helmet", "vest"} <= names:
        raise ValueError("Assessment requires model classes person, helmet and vest; use PPE-trained weights")
    workers, unmatched = associate_ppe(report["detections"], report["image_width"], report["image_height"],
                                       report["image_size"], rules)
    entries = _validate_visibility(visibility, workers, source_sha256)
    poses = report.get("poses")
    auto, held = {}, {}
    if poses is not None:
        from ppe_compliance.pose import held_helmet_notes, pose_evidence, pose_helmet_rescue

        auto = pose_evidence(workers, poses, pose_rules)
        scale = report["image_size"] / max(report["image_width"], report["image_height"])
        unmatched = pose_helmet_rescue(workers, unmatched, report["detections"], auto, pose_rules,
                                       association_rules=rules, scale=scale)
        held = held_helmet_notes(workers, unmatched, report["detections"], auto)
    for worker in workers:
        human = entries.get(worker["worker_id"], {})
        machine = auto.get(worker["worker_id"], {})
        entry, sources = {}, {}
        for region in ("head_visible", "torso_visible"):
            if human.get(region) is not None:
                entry[region], sources[region] = human[region], "reviewer"
            elif machine.get(region) is not None:
                entry[region], sources[region] = machine[region], "pose keypoints"
        if poses is not None:
            worker["pose"] = {key: machine.get(key) for key in ("pose_matched", "pose_iou", "head_visible", "torso_visible")}
        reasons = list(worker["quality_issues"])
        unconfirmed, pose_missing = [], []
        for kind, region in (("helmet", "head_visible"), ("vest", "torso_visible")):
            evidence = worker[kind]
            evidence["region_visible"] = entry.get(region)
            if region in sources:
                evidence["region_visible_source"] = sources[region]
            state = evidence["state"]
            if entry.get(region) is False:
                reasons.append(f"{kind}: region marked not clearly visible by reviewer")
            if state in {"ambiguous", "uncertain"}:
                reasons.append(f"{kind}: {state} association evidence")
            elif state == "not_detected":
                unconfirmed.append(kind)
                if entry.get(region) is not True:
                    reasons.append(f"{kind}: no match and region visibility unknown")
                elif sources.get(region) == "pose keypoints":
                    pose_missing.append(kind)
        # Pose-confirmed absence: the region was seen by the pose model and no
        # matching PPE was found. A border crop (e.g. upper-body webcam view) or
        # an unseen *other* region does not hide it; weak, tiny or overlapping
        # workers stay in review because the keypoints may belong to someone else.
        blocking = [r for r in worker["quality_issues"] if not r.startswith("person touches image border")]
        if (sources.get("head_visible") == sources.get("torso_visible") == "pose keypoints"
                and entry.get("head_visible") is True and entry.get("torso_visible") is True):
            # Both regions were seen by the pose model, so a border crop cannot hide them.
            reasons = [r for r in reasons if not r.startswith("person touches image border")]
        if pose_missing and not blocking:
            worker["status"] = "potential violation"
            violations = []
            for kind in pose_missing:
                region = "head" if kind == "helmet" else "torso"
                note = f" ({held[worker['worker_id']]})" if kind == "helmet" and worker["worker_id"] in held else ""
                violations.append(f"no {kind} detected although the {region} is visible (pose keypoints){note}")
            reasons = violations + [f"also: {reason}" for reason in reasons]
        elif reasons:
            worker["status"] = "review required"
        elif unconfirmed:
            worker["status"] = "potential violation"
            reasons = [f"{kind} not confirmed in a human-reviewed visible region; absence is not proven" for kind in unconfirmed]
        else:
            worker["status"] = "PPE detected"
            reasons = ["Both required items have plausible region matches; wearing state is not proven"]
        worker["reasons"] = reasons
    counts = Counter(w["status"] for w in workers)
    result = {"schema_version": 1, "source": report["source"], "source_sha256": source_sha256,
            "weights": report["weights"], "image_width": report["image_width"],
            "weights_sha256": report.get("weights_sha256"), "device": report.get("device"),
            "image_height": report["image_height"], "image_size": report["image_size"],
            "detection_confidence": report["confidence_threshold"], "rules": asdict(rules),
            "visibility_source": ("human-reviewed file + pose keypoints" if visibility is not None and poses is not None
                                  else "human-reviewed file" if visibility is not None
                                  else "pose keypoints (automatic)" if poses is not None else "not supplied"),
            "worker_id_scope": "frame-local, ordered by person bounding box; not tracking IDs",
            "detection_id_scope": "zero-based index into companion detections.json detections list",
            "workers": workers, "unmatched_equipment": unmatched,
            "detection_validation": report.get("detection_validation"),
            "summary": {"workers": len(workers), **{status: counts[status] for status in
                        ("PPE detected", "potential violation", "review required")}},
            "note": "Heuristic visible-PPE assessment, not a safety guarantee. Missing detections do not prove absence. No detected workers does not establish an empty or safe scene."}
    if poses is not None:
        result["pose_weights"] = report.get("pose_weights")
        result["note"] += (" Pose keypoints decide head/torso visibility automatically: a visible region without"
                           " the matching PPE is a potential violation; unseen regions stay in review.")
    return result
