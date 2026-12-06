"""Pose-aware visibility: automatic violations without a pose model download."""

import unittest

from ppe_compliance.association import AssociationRules
from ppe_compliance.compliance import assess_detections
from ppe_compliance.pose import PoseRules, match_poses, region_visibility
from ppe_compliance.tracking import WorkerTracker
from test_assessment import HELMET, PERSON, SOURCE, VEST, detection, report

HIDDEN = [0., 0., 0.]


def keypoints(head=True, torso=True, wrist=None, head_at=(195, 95)):
    """COCO-17 keypoints for PERSON [100, 60, 300, 560]; 0.9 = seen, 0 = unseen."""
    points = [HIDDEN] * 17
    if head:
        x, y = head_at
        points[0], points[1], points[2] = [x, y, .9], [x-10, y-8, .9], [x+10, y-8, .9]
    if torso:
        points[5], points[6] = [150, 160, .9], [250, 160, .9]
        points[11], points[12] = [160, 340, .9], [240, 340, .9]
    if wrist:
        points[9] = [*wrist, .9]
    return points


def pose(box=PERSON["bbox_xyxy"], **kwargs):
    return {"bbox_xyxy": list(box), "confidence": .9, "keypoints": keypoints(**kwargs)}


def assess_pose(items, poses, **kwargs):
    value = report(items)
    value["poses"] = poses
    value["pose_weights"] = "yolo11n-pose.pt"
    return assess_detections(value, SOURCE, **kwargs)


class VisibilityRuleTests(unittest.TestCase):
    def test_head_and_torso_need_confident_keypoints(self):
        self.assertEqual(region_visibility(keypoints(), PoseRules()), (True, True))
        self.assertEqual(region_visibility(keypoints(head=False, torso=False), PoseRules()), (None, None))

    def test_low_keypoint_scores_are_unknown_not_absent(self):
        weak = [[x, y, .3] for x, y, _ in keypoints()]
        self.assertEqual(region_visibility(weak, PoseRules()), (None, None))

    def test_pose_matching_is_one_to_one_by_iou(self):
        workers = [{"worker_id": "W1", "bbox_xyxy": [100, 60, 300, 560]},
                   {"worker_id": "W2", "bbox_xyxy": [400, 60, 600, 560]}]
        poses = [pose([405, 62, 598, 555]), pose([102, 61, 299, 558])]
        self.assertEqual({k: v[0] for k, v in match_poses(workers, poses, PoseRules()).items()}, {0: 1, 1: 0})

    def test_invalid_rules_are_rejected(self):
        with self.assertRaises(ValueError):
            PoseRules(min_head_keypoints=0)
        with self.assertRaises(ValueError):
            PoseRules(keypoint_confidence=1.5)


class PoseComplianceTests(unittest.TestCase):
    def test_visible_head_without_helmet_is_a_violation(self):
        worker = assess_pose([PERSON, VEST], [pose()])["workers"][0]
        self.assertEqual(worker["status"], "potential violation")
        self.assertEqual(worker["helmet"]["region_visible_source"], "pose keypoints")
        self.assertIn("head is visible", worker["reasons"][0])

    def test_no_ppe_with_visible_body_flags_both_items(self):
        worker = assess_pose([PERSON], [pose()])["workers"][0]
        self.assertEqual(worker["status"], "potential violation")
        self.assertEqual(len([r for r in worker["reasons"] if "visible (pose keypoints)" in r]), 2)

    def test_hidden_head_stays_in_review(self):
        worker = assess_pose([PERSON, VEST], [pose(head=False)])["workers"][0]
        self.assertEqual(worker["status"], "review required")

    def test_full_ppe_is_still_green(self):
        result = assess_pose([PERSON, HELMET, VEST], [pose()])
        self.assertEqual(result["workers"][0]["status"], "PPE detected")
        self.assertEqual(result["visibility_source"], "pose keypoints (automatic)")

    def test_missing_helmet_wins_over_unseen_torso(self):
        worker = assess_pose([PERSON], [pose(torso=False)])["workers"][0]
        self.assertEqual(worker["status"], "potential violation")
        self.assertTrue(any(r.startswith("also: vest") for r in worker["reasons"]))

    def test_low_confidence_person_stays_in_review(self):
        weak = detection("person", PERSON["bbox_xyxy"], .3)
        worker = assess_pose([weak, VEST], [pose()])["workers"][0]
        self.assertEqual(worker["status"], "review required")

    def test_upper_body_crop_at_image_border_can_still_be_a_violation(self):
        cropped = detection("person", [100, 60, 300, 640])
        worker = assess_pose([cropped, VEST], [pose([100, 60, 300, 640], torso=False)])["workers"][0]
        self.assertEqual(worker["status"], "potential violation")
        self.assertTrue(any("border" in r for r in worker["reasons"]))

    def test_border_crop_does_not_block_green_when_pose_sees_both_regions(self):
        cropped = detection("person", [100, 60, 300, 640])
        box = [100, 60, 300, 640]
        self.assertEqual(assess_pose([cropped, HELMET, VEST], [pose(box)])["workers"][0]["status"], "PPE detected")
        self.assertEqual(assess_pose([cropped, HELMET, VEST], [pose(box, torso=False)])["workers"][0]["status"],
                         "review required")
        self.assertEqual(assess_detections(report([cropped, HELMET, VEST]), SOURCE)["workers"][0]["status"],
                         "review required")

    def test_unmatched_pose_leaves_original_behaviour(self):
        worker = assess_pose([PERSON, VEST], [pose([500, 0, 640, 200])])["workers"][0]
        self.assertEqual(worker["status"], "review required")
        self.assertFalse(worker["pose"]["pose_matched"])

    def test_human_reviewer_overrides_pose(self):
        from ppe_compliance.compliance import visibility_template
        result = assess_pose([PERSON, VEST], [pose()])
        template = visibility_template(result["workers"], SOURCE)
        template["workers"]["W1"]["head_visible"] = False
        worker = assess_pose([PERSON, VEST], [pose()], visibility=template)["workers"][0]
        self.assertEqual(worker["status"], "review required")
        self.assertEqual(worker["helmet"]["region_visible_source"], "reviewer")

    def test_helmet_in_hand_is_explained(self):
        held = detection("helmet", [270, 330, 330, 380])
        worker = assess_pose([PERSON, held, VEST], [pose(wrist=(300, 355))])["workers"][0]
        self.assertEqual(worker["status"], "potential violation")
        self.assertIn("in hand", worker["reasons"][0])

    def test_crouching_worker_helmet_is_rescued_by_head_keypoints(self):
        # Head is low in a wide crouching box: outside the upright head band.
        crouch = detection("person", [100, 200, 400, 500])
        helmet = detection("helmet", [300, 380, 360, 430])
        assert assess_detections(report([crouch, helmet, VEST]), SOURCE)["workers"][0]["helmet"]["state"] == "not_detected"
        worker = assess_pose([crouch, helmet], [pose([100, 200, 400, 500], head_at=(330, 410))])["workers"][0]
        self.assertEqual(worker["helmet"]["state"], "matched")
        self.assertEqual(worker["helmet"]["association_method"], "pose head keypoints")

    def test_pose_rescue_preserves_uncertainty_below_either_equipment_limit(self):
        box = [100, 200, 400, 500]
        crouch = detection("person", box)
        for helmet, rules in (
            (detection("helmet", [300, 380, 360, 430], .6), AssociationRules(min_confidence=.7)),
            (detection("helmet", [300, 380, 360, 430]), AssociationRules(min_equipment_size=45)),
        ):
            with self.subTest(rules=rules):
                result = report([crouch, helmet])
                result["image_size"] = 640
                result["image_width"] = 800
                result["poses"] = [pose(box, head_at=(330, 410), torso=False)]
                worker = assess_detections(result, SOURCE, rules=rules)["workers"][0]
                self.assertEqual(worker["helmet"]["state"], "uncertain")
                self.assertEqual(worker["status"], "review required")

    def test_without_poses_report_is_unchanged(self):
        result = assess_detections(report([PERSON, VEST]), SOURCE)
        self.assertNotIn("pose_weights", result)
        self.assertNotIn("pose", result["workers"][0])
        self.assertEqual(result["workers"][0]["status"], "review required")


class ViolationConfirmationTests(unittest.TestCase):
    def test_single_frame_violation_is_not_raised(self):
        tracker = WorkerTracker()
        first = tracker.update(assess_pose([PERSON, VEST], [pose()]), 0)
        self.assertEqual(first["workers"][0]["status"], "review required")
        self.assertEqual(first["workers"][0]["display_label"], "Confirming violation")

    def test_brief_review_interrupts_badge_without_starting_a_new_episode(self):
        tracker = WorkerTracker()
        violation = assess_pose([PERSON, VEST], [pose()])
        review = assess_pose([PERSON, VEST], [pose(head=False)])
        for at in (0, .1, .21):
            tracker.update(violation, at)
        self.assertEqual(tracker.update(review, .3)["workers"][0]["status"], "review required")
        self.assertEqual(tracker.update(violation, .4)["workers"][0]["status"], "review required")
        tracker.update(violation, .5)
        result = tracker.update(violation, .61)
        self.assertEqual(result["workers"][0]["status"], "potential violation")
        self.assertEqual(result["status_events"], [])

    def test_repeated_violation_is_confirmed_with_event(self):
        tracker = WorkerTracker()
        for at in (0, .1, .21):
            result = tracker.update(assess_pose([PERSON, VEST], [pose()]), at)
        self.assertEqual(result["workers"][0]["status"], "potential violation")
        self.assertEqual(result["status_events"][-1]["status"], "potential violation")


if __name__ == "__main__":
    unittest.main()
