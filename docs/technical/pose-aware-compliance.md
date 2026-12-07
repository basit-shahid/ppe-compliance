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

In full video analysis with automatic visibility, a violation must be observed on
**3 consecutive analyses over ≥ 0.2 s** before it is shown in red, even without
`--track`. The same confirmation applies to live and sampled review when tracking is
on (as it is in the web app). Until then the overlay badge reads **Review**
(status: `review required`). Untracked full analysis keeps frame-local IDs and
does not write an event log or snapshots.

A brief interruption in evidence hides the red badge until the violation is
confirmed again. It remains the same episode until a different status is confirmed
or the track is reset, so seeing red again after a brief interruption does not
create a second event or snapshot.

With tracking enabled, full video analysis, live camera, and browser or desktop
recorded review (`review_recorded_video`) log confirmed episodes in `events.jsonl`.
Eligible events link to an annotated JPEG in `violations/`; snapshots are limited
to one per track every 30 seconds. Both **Analyze video** and browser recorded
review show the saved snapshots in a gallery. Recorded review only analyzes
sampled frames; choose **Analyze video** for evidence from every processed frame.

## Code map

| File | Role |
| --- | --- |
| `src/ppe_compliance/pose.py` | `PoseEstimator`, keypoint → visibility rules, pose/worker matching, crouching-helmet rescue, held-helmet note |
| `src/ppe_compliance/detector.py` | `FrameDetector(..., pose_weights=...)` runs the pose model on the same frame and adds `poses` to the report |
| `src/ppe_compliance/compliance.py` | merges human + pose visibility; pose-confirmed absence → potential violation |
| `src/ppe_compliance/tracking.py` | violations also need repeated evidence before display |
| `video_pipeline.py`, `live_pipeline.py` | violation snapshots + summary fields `automatic_visibility`, `violation_snapshots` |
| `cli.py`, `interface.py`, `browser_preview.py`, `app/streamlit_app.py` | `--auto-visibility` / `--pose-weights`; UI toggle and violation gallery |
| `tests/test_pose.py` | 19 tests: visibility rules, statuses, overrides, rescue, held helmet, debounce |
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

Results on all 200 validation images (final weights of the 30-epoch CPU reproduction
[baseline-002-cpu](../experiments/baseline-002-cpu/), mAP50 0.902; files in
[experiments/pose-aware/](../experiments/pose-aware/)):

| Workers | Rules | Missing helmet caught | Helmet alarm precision | Missing vest caught | Vest alarm precision | False alarm on compliant worker (helmet / vest) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Near (≥ 80 px) | Original | 0% | — | 0% | — | 0% / 0% |
| Near (≥ 80 px) | **Pose-aware** | **85.0%** | **98.8%** | **87.7%** | **95.9%** | 0.5% / 1.5% |
| Far (< 80 px) | Both | 0% (review by design) | — | 0% | — | 0% / 0% |
| All | Pose-aware | 48.9% | 98.8% | 56.3% | 95.9% | 0.4% / 0.9% |

"Near" means the worker is at least 80 px tall at the 640 px model input — the size
below which the original association rules already send a worker to review. The
original rules catch no violations at any distance; pose-aware rules catch about
85–88% of near violations with about 1% false alarms. Missing PPE shown as green
(the dangerous error) is unchanged at 1–5%, because it comes from the
detector seeing a helmet/vest that the labels say is absent, not from the rules.

### Things tried and not adopted

| Idea | Result (60-image subset) | Decision |
| --- | --- | --- |
| Lower the 80 px small-worker limit to 40–60 px | Far workers then fail on "head not visible" instead; helmet recall unchanged, precision 100% → 94% | Keep 80 px |
| Run at 960 px instead of 640 px | Helmet recall +1 pt, precision 100% → 89%, ~2× slower | Keep 640 px |
| Crop-based pose (pose model on each enlarged worker crop) | Helmet recall 16% → 23% overall, precision 100% → 84% | Not adopted; precision matters more for alarms |

Distant workers remain a limitation: a better camera position, a zoomed CCTV view
or a model trained on local distant footage is the realistic fix.

## Limitations

- Keypoints show that a region is visible, not that PPE is *worn correctly*.
- The pose model is COCO-trained; heavy PPE, unusual clothing or extreme angles can
  lower keypoint scores (→ more review, not false violations).
- Ground truth in the experiment comes from the source dataset's own labels and its
  validation split shares scenes with training (see dataset audit); an independent
  real-camera test set remains the strongest evidence.
