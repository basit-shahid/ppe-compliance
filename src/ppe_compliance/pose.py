"""Pose-aware visibility: decide automatically whether a worker's head/torso is visible.

The original policy (compliance.py) only reports a potential violation when a
human reviewer confirms that the relevant body region is visible. This module
replaces that manual step with COCO body keypoints from a pretrained YOLO pose
model:

* head visible  -> enough confident face/head keypoints (nose, eyes, ears)
* torso visible -> both shoulders and at least one hip are confident

Visibility is only ever set to ``True`` (seen) or ``None`` (unknown). A low
keypoint score means "not seen", which may be occlusion, so it never becomes
evidence of absence. Unknown visibility keeps the conservative "review required"
outcome from the original design.

Pose keypoints are also used to:

* rescue helmet ownership when the fixed head band of an upright worker misses a
  crouching or bending worker (the helmet box must contain the head keypoints);
* explain a helmet held in a hand (helmet box contains a wrist keypoint).
"""

from dataclasses import asdict, dataclass
import math

from ppe_compliance.association import equipment_meets_limits, iou

# COCO-17 keypoint indices used by Ultralytics pose models.
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
HEAD_POINTS = (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR)
DEFAULT_POSE_WEIGHTS = "yolo11n-pose.pt"


@dataclass(frozen=True)
class PoseRules:
    keypoint_confidence: float = 0.5   # minimum keypoint score to count as "seen"
    min_head_keypoints: int = 2        # of nose/eyes/ears
    min_pose_iou: float = 0.5          # pose person box vs PPE-model person box
    helmet_head_expand: float = 0.25   # helmet box growth when checking head points

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if not 0 < self.keypoint_confidence <= 1 or not 0 < self.min_pose_iou <= 1:
            raise ValueError("keypoint_confidence and min_pose_iou must be in (0, 1]")
        if type(self.min_head_keypoints) is not int or not 1 <= self.min_head_keypoints <= len(HEAD_POINTS):
            raise ValueError("min_head_keypoints must be an integer from 1 to 5")
        if self.helmet_head_expand < 0:
            raise ValueError("helmet_head_expand must be nonnegative")


def _seen(keypoints, index, threshold):
    point = keypoints[index] if index < len(keypoints) else None
    return point is not None and len(point) == 3 and point[2] >= threshold


def _points(keypoints, indices, threshold):
    return [keypoints[i][:2] for i in indices if _seen(keypoints, i, threshold)]


def _contains(box, point, expand=0.0):
    width, height = box[2]-box[0], box[3]-box[1]
    return (box[0]-expand*width <= point[0] <= box[2]+expand*width and
            box[1]-expand*height <= point[1] <= box[3]+expand*height)


def match_poses(workers, poses, rules):
    """Greedy one-to-one match of pose detections to PPE-model workers by IoU."""
    pairs = sorted(((iou(worker["bbox_xyxy"], pose["bbox_xyxy"]), wi, pi)
                    for wi, worker in enumerate(workers) for pi, pose in enumerate(poses)), reverse=True)
    used_workers, used_poses, matches = set(), set(), {}
    for overlap, wi, pi in pairs:
        if overlap < rules.min_pose_iou:
            break
        if wi not in used_workers and pi not in used_poses:
            used_workers.add(wi)
            used_poses.add(pi)
            matches[wi] = (pi, overlap)
    return matches


def region_visibility(keypoints, rules):
    """Return (head_visible, torso_visible) as True or None (unknown)."""
    threshold = rules.keypoint_confidence
    head = len(_points(keypoints, HEAD_POINTS, threshold)) >= rules.min_head_keypoints
    torso = (_seen(keypoints, LEFT_SHOULDER, threshold) and _seen(keypoints, RIGHT_SHOULDER, threshold) and
             (_seen(keypoints, LEFT_HIP, threshold) or _seen(keypoints, RIGHT_HIP, threshold)))
    return (True if head else None), (True if torso else None)


def pose_evidence(workers, poses, rules=None):
    """Per-worker automatic visibility and keypoint summaries.

    Returns ``{worker_id: {...}}``. Workers without a matching pose are marked
    ``pose_matched: False`` with unknown visibility.
    """
    rules = rules or PoseRules()
    matches = match_poses(workers, poses, rules)
    evidence = {}
    for index, worker in enumerate(workers):
        if index not in matches:
            evidence[worker["worker_id"]] = {"pose_matched": False, "head_visible": None,
                                             "torso_visible": None, "head_points": [], "wrist_points": []}
            continue
        pose_index, overlap = matches[index]
        keypoints = poses[pose_index]["keypoints"]
        head, torso = region_visibility(keypoints, rules)
        evidence[worker["worker_id"]] = {
            "pose_matched": True, "pose_iou": round(overlap, 4), "head_visible": head, "torso_visible": torso,
            "head_points": _points(keypoints, HEAD_POINTS, rules.keypoint_confidence),
            "wrist_points": _points(keypoints, (LEFT_WRIST, RIGHT_WRIST), rules.keypoint_confidence)}
    return evidence


def pose_helmet_rescue(workers, unmatched, detections, evidence, rules=None, *, association_rules, scale):
    """Attach unmatched helmets to workers whose head keypoints they contain.

    Only helmets rejected for geometry ("no plausible head/torso region") are
    considered, and only when exactly one worker qualifies. Ambiguous or
    low-confidence rejections are never overridden.
    """
    rules = rules or PoseRules()
    uncertain = set()
    remaining = []
    for item in unmatched:
        if item["class_name"] != "helmet" or item["reason"] != "no plausible head/torso region":
            remaining.append(item)
            continue
        helmet = detections[item["detection_id"]]
        box = helmet["bbox_xyxy"]
        owners = []
        for worker in workers:
            points = evidence.get(worker["worker_id"], {}).get("head_points", [])
            if (worker["helmet"]["state"] == "not_detected" and points and
                    all(_contains(box, point, rules.helmet_head_expand) for point in points)):
                owners.append(worker)
        if not equipment_meets_limits(helmet, association_rules, scale):
            uncertain.update(worker["worker_id"] for worker in owners)
            remaining.append(item)
        elif len(owners) == 1:
            owners[0]["helmet"] = {"state": "matched", "detection_id": item["detection_id"],
                                   "confidence": helmet["confidence"],
                                   "association_score": None, "association_method": "pose head keypoints"}
        else:
            remaining.append(item)
    for worker in workers:
        if worker["worker_id"] in uncertain and worker["helmet"]["state"] == "not_detected":
            worker["helmet"]["state"] = "uncertain"
    return remaining


def held_helmet_notes(workers, unmatched, detections, evidence):
    """Return {worker_id: note} for helmets that contain a worker's wrist keypoint."""
    notes = {}
    for item in unmatched:
        if item["class_name"] != "helmet":
            continue
        box = detections[item["detection_id"]]["bbox_xyxy"]
        for worker in workers:
            wrists = evidence.get(worker["worker_id"], {}).get("wrist_points", [])
            if worker["helmet"]["state"] == "not_detected" and any(_contains(box, p, .15) for p in wrists):
                notes[worker["worker_id"]] = "helmet detected in hand, not on head"
    return notes


class PoseEstimator:
    """Load a pretrained YOLO pose model once and return JSON-compatible poses."""

    def __init__(self, weights=DEFAULT_POSE_WEIGHTS, confidence=0.25, image_size=640, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        if getattr(self.model, "task", None) != "pose":
            raise ValueError("Pose weights must be a YOLO pose model, e.g. yolo11n-pose.pt")
        self.weights = str(weights)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def estimate(self, frame):
        result = self.model.predict(source=frame, conf=self.confidence, imgsz=self.image_size,
                                    device=self.device, verbose=False, classes=[0])[0]
        poses = []
        if result.boxes is None or result.keypoints is None:
            return poses
        boxes = result.boxes.xyxy.tolist()
        scores = result.boxes.conf.tolist()
        points = result.keypoints.data.tolist()  # [n, 17, 3] -> x, y, confidence
        for box, score, keypoints in zip(boxes, scores, points):
            poses.append({"bbox_xyxy": [float(v) for v in box], "confidence": float(score),
                          "keypoints": [[float(x), float(y), float(c)] for x, y, c in keypoints]})
        return poses
