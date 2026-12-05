# Phase 8: Pose-aware automatic violation detection

Contribution by Aizaz Noor (branch `feature/pose-aware-compliance`).
Builds on Phase 4 (worker association) and Phase 5/6 (video, camera, UI) without
changing their default behaviour: everything below is **opt-in** on the CLI
(`--auto-visibility`) and **on by default in the web app** (toggle in the sidebar).

## Problem this solves

The original policy is deliberately conservative: a missing helmet or vest is only
called a *potential violation* when a human reviewer confirms, in a
`visibility-template.json`, that the head or torso is clearly visible. Video,
camera and the web app never have that file, so in practice **every worker without
PPE was shown as "review required" and the system could not raise a violation** —
the headline promise of the proposal ("Helmet: NO → PPE VIOLATION").

## Idea

Replace the manual visibility step with **body keypoints** from a pretrained
YOLO11n-pose model (COCO, 17 keypoints, no extra training):

| Region | Considered visible when | Otherwise |
| --- | --- | --- |
| Head | ≥ 2 of nose / eyes / ears have keypoint score ≥ 0.5 | unknown |
| Torso | both shoulders and at least one hip have score ≥ 0.5 | unknown |

Visibility is only ever **seen** or **unknown**, never "absent": a low keypoint score
can mean occlusion, so it keeps the original "review required" outcome.

| Situation | Original rules | Pose-aware rules |
| --- | --- | --- |
| Helmet + vest matched | PPE detected | PPE detected |
| Head clearly visible, no helmet | review required | **potential violation — NO HELMET** |
| Torso visible, no vest | review required | **potential violation — NO VEST** |
| Head turned away / occluded, no helmet | review required | review required |
| Helmet held in a hand, head visible | review required | potential violation, explained "helmet detected in hand, not on head" |
| Crouching worker, helmet outside the fixed head band | review required | helmet matched via head keypoints → PPE detected |
| Upper-body webcam view cropped at the frame border | review required | violation still possible (border crop does not hide a visible head) |
| Low-confidence, tiny or overlapping worker | review required | review required (keypoints may belong to someone else) |
| Reviewer supplied a visibility file | reviewer decides | reviewer still overrides pose per region |

## Temporal confirmation and evidence

With `--track` (always on in the web app), a violation must be observed on
**3 consecutive analyses over ≥ 0.2 s** before it is shown in red — the same
debounce the original tracker used for green. Until then the badge reads
"Confirming violation". When confirmed, the tracker emits a `status_changed`
event and the annotated frame is saved to `violations/<event>-<track>-frame<N>.jpg`;
the event in `events.jsonl` links the snapshot. The web app shows these snapshots
as a violation log under video results. This also delivers the proposal's
"violation screenshots & logs" future-scope item.

## Code map

| File | Role |
| --- | --- |
| `src/ppe_compliance/pose.py` | `PoseEstimator`, keypoint → visibility rules, pose/worker matching, crouching-helmet rescue, held-helmet note |
| `src/ppe_compliance/detector.py` | `FrameDetector(..., pose_weights=...)` runs the pose model on the same frame and adds `poses` to the report |
| `src/ppe_compliance/compliance.py` | merges human + pose visibility; pose-confirmed absence → potential violation |
| `src/ppe_compliance/tracking.py` | violations also need repeated evidence before display |
| `video_pipeline.py`, `live_pipeline.py` | violation snapshots + summary fields `automatic_visibility`, `violation_snapshots` |
| `cli.py`, `interface.py`, `browser_preview.py`, `app/streamlit_app.py` | `--auto-visibility` / `--pose-weights`; UI toggle and violation gallery |
| `tests/test_pose.py` | 18 tests: visibility rules, statuses, overrides, rescue, held helmet, debounce |
| `scripts/evaluate_violations.py` | worker-level violation experiment (below) |
| `scripts/cross_dataset_eval.py` | detector evaluation on another dataset (e.g. Roboflow v27 test split) |

## Usage

```bash
ppe assess --source photo.jpg --auto-visibility
ppe video  --source clip.mp4 --track --auto-visibility
ppe webcam --camera 0 --low-latency --track --auto-visibility
```

`yolo11n-pose.pt` (6 MB, AGPL-3.0, Ultralytics) downloads to `models/` on first use.
CPU cost: a second nano model per analyzed frame, roughly doubling inference time.

## Experiment: does pose-aware visibility actually find violations?

The Construction-PPE source labels include `no_helmet` and `no_vest` boxes, which
the three-class training data discards. They give worker-level ground truth for
"this person is missing PPE" on the validation split, which was not used for
training. `scripts/evaluate_violations.py` runs the detector once per image and
scores **both rule sets on the same detections**, so only the rules differ.

Results: see [experiments/pose-aware/](experiments/pose-aware/).

## Limitations

- Keypoints show that a region is visible, not that PPE is *worn correctly*.
- The pose model is COCO-trained; heavy PPE, unusual clothing or extreme angles can
  lower keypoint scores (→ more review, not false violations).
- Ground truth in the experiment comes from the source dataset's own labels and its
  validation split shares scenes with training (see dataset audit); an independent
  real-camera test set remains the strongest evidence.
