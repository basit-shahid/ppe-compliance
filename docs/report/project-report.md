# PPE Vision: Worker PPE Detection and Evidence Review

Final implementation report. Status: 16 November 2026, updated 7 December 2026
with Phase 8 (pose-aware violations and local site-condition testing).

This report documents the implemented software and recorded development evidence.
A first independent check on 62 human-labelled workers in real Pakistani photos is
reported in Section 11; a larger, two-labeller test on real site-camera footage remains
future work.

**Team:** Aizaz Noor, Abdul Basit Shahid and Muhammad Abdullah.

## 1. Abstract and project objectives

PPE Vision is a local computer-vision prototype for reviewing workers, helmets
and high-visibility safety clothing in images, recorded video and camera feeds.
A fine-tuned YOLO11 nano detector supplies object locations and scores. A separate
geometry-based association layer assigns plausible equipment ownership, and a
conservative policy explains whether the evidence supports PPE detected, review
required or a human-reviewable potential violation. Phase 8 adds a pretrained
YOLO11n-pose model that checks whether each worker's head and torso are actually
visible, so a visible head without a helmet or a visible torso without a vest can be
reported automatically as a potential violation instead of always going to review.

The project combines dataset auditing, model fine-tuning, worker evidence rules,
session tracking, video processing, structured reporting, an inspection interface
and reproducible software checks. It assists a reviewer; it does not establish
overall site safety or prove that a detected object is worn correctly.

The implemented objectives are three-class local inference, understandable
worker-level evidence, uncertainty-aware results, recorded/live workflows,
artifact export and an explainable demonstration. Independent worker accuracy and
sustained deployment speed are evaluation objectives still requiring new data.

## 2. Current implementation and scope

| Area | Position at this report |
| --- | --- |
| Environment and CLI | Installed local Python package; image, video and camera commands |
| Dataset preparation | Audited three-class training/validation derivative |
| Model training | Recorded 30-epoch Colab baseline; selected weights checked locally |
| Worker evidence | Head/torso ownership, uncertainty, visibility and explanatory statuses |
| Video | Every-frame processing, tracking, H.264 dashboard and JSONL reports |
| Camera and smooth review | Separate moving source and timestamped sampled AI panes |
| Frontend | PPE Vision inspection workspace, comparison, worker evidence, guides and validation page |
| Automatic violations (Phase 8) | Pose-keypoint head/torso visibility, confirmed over repeated frames, violation snapshots and event log |
| Local-condition testing (Phase 8) | Phone/CCTV stream input, simulated site-condition benchmark, field-test labelling and scoring workflow |
| Software checks | 253 automated unit, integration and UI tests plus real-model smoke verification |
| Independent evaluation | Field-test workflow implemented; 62 real Pakistani workers labelled and scored (near: 75% of violations caught, 92% of alarms correct); two-labeller site test remains future work |

No restricted-zone model, face identification, equipment certification check or
autonomous enforcement system is claimed. Runtime inference uses local weights,
not a paid or remote AI API.

## 3. Dataset, provenance and preparation

The selected development source is Ultralytics Construction-PPE, retrieved in
November 2026. Its source IDs Person=5, helmet=0 and vest=2 were remapped to
person=0, helmet=1 and vest=2. The reviewed split contains 799 training and 200
validation images; one training exclusion is documented and background examples
are retained.

Preparation validates annotations and records hashes, exclusions and class counts.
It refuses to overwrite an existing prepared destination. Machine-specific
dataset YAML, full data and model weights remain local ignored artifacts.

The source vest class includes high-visibility shirts and jackets. Annotation
completeness, recurring/generated scenes and lack of an independent test split
limit the claims supported by this development source. Randomly selecting more
nearby frames from the same scenes would not establish independence.

Dataset/sample attribution and publisher-stated CC BY 4.0 image/annotation terms
are recorded in docs/technical/dataset-attribution.md. Software/model licensing is a separate
distribution consideration. The included UI sample is an unmodified development
validation image; overlays are generated on a copy.

## 4. Training and saved validation results

The recorded baseline fine-tuned YOLO11 nano on a Colab Tesla T4 for 30 epochs
using image size 640, batch 8 and seed 42. The saved best model is used at runtime;
the app does not retrain. Model classes are read from the weights and PPE
assessment rejects general weights lacking the three required labels.

| Development validation metric | Recorded result |
| --- | --- |
| Mean precision | 94.99% |
| Mean recall | 83.54% |
| mAP at IoU 0.5 | 90.08% |
| mAP at IoU 0.5:0.95 | 71.15% |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Person | 95.26% | 87.32% | 91.11% |
| Helmet | 92.82% | 76.53% | 83.89% |
| Vest | 96.88% | 86.76% | 91.55% |

These values come from docs/experiments/baseline-001/validation-metrics.json.
They are object detection validation measurements, not independent compliance
accuracy. Helmet recall is the weakest class result. Validator operating points
are not necessarily the UI's default confidence threshold.

The checked model SHA-256 is
42538d40127ef78117cfade974369bf8ae993182442232b8faf670fd4cbc1448.
Training configuration, provenance and environment evidence are retained separately
from runtime artifacts.

### CPU reproduction (baseline-002-cpu)

To check that training is reproducible without a GPU, baseline-001 was retrained with
identical settings on a laptop CPU (Intel Core i7-7600U). The run was interrupted
after epoch 17 and resumed from its last checkpoint to complete all 30 epochs.

| Validation metric | baseline-001 (Colab T4) | baseline-002-cpu |
| --- | --- | --- |
| Mean precision | 94.99% | 93.76% |
| Mean recall | 83.54% | 84.57% |
| mAP at IoU 0.5 | 90.08% | 90.19% |
| mAP at IoU 0.5:0.95 | 71.15% | 71.92% |
| Helmet mAP at IoU 0.5 | 83.58% | 83.7% |

The two runs agree within about one point. The Phase 8 measurements in section 11
use the baseline-002-cpu weights (SHA-256 c3b777f7...); evidence is in
docs/experiments/baseline-002-cpu/.

## 5. Runtime architecture and data flow

The main data flow is:

```text
UI / CLI -> validate input -> decode BGR pixels -> YOLO prediction
         -> validate boxes -> associate PPE -> explain worker status
         -> optional session tracking -> render copy -> export evidence
```

detector.py loads the model and adapts its results to plain Python data.
association.py performs geometric ownership. compliance.py applies visibility and
quality policy. rendering.py draws evidence. tracking.py handles session-local
identity and confirmed changes. video_pipeline.py streams every-frame work;
live_pipeline.py and recorded_preview.py separate moving source display from
sampled AI. interface.py and the Streamlit app adapt this shared core to user
actions. evaluation.py measures frozen worker outcomes.

Images are decoded as BGR arrays. Detections contain class name/ID, confidence
and [left, top, right, bottom] pixel coordinates. Workers contain person evidence,
helmet/vest ownership states, quality issues, status and reasons. Reports include
the source/model hashes, settings and coordinate interpretation.

Still-image actions load a detector per analysis. Video loops reuse one detector
across frames. There is no global shared mutable model cache.

## 6. Equipment ownership and uncertainty policy

Helmet centers must plausibly lie in a head region spanning approximately the
top 32% of a person box, with a small allowance above/around the box. Vests must
plausibly occupy the upper/middle torso. Region coverage, relative dimensions,
horizontal alignment and evidence strength gate candidate ownership.

The association score weights region coverage by 0.8 and horizontal centering by
0.2. Coverage must be at least 0.65. Candidate scores within 0.15 are ambiguous.
A single equipment detection cannot satisfy two workers. Extra candidates and
unmatched/weak items are retained in diagnostics.

The default detector threshold of 0.25 retains candidates; the evidence threshold
of 0.50 determines whether matches are sufficiently strong. Small people/equipment,
border truncation, worker overlap and ambiguous ownership trigger review. A
bottom-cropped vest exception can preserve a plausible torso match, but border
visibility still prevents an unsupported positive decision.

| Worker status | Interpretation |
| --- | --- |
| PPE detected | Both required items plausibly match and no quality/visibility warning applies |
| review required | Uncertain evidence, missing item with unknown visibility or another quality warning |
| potential violation | Item unconfirmed in a region shown to be visible (human-reviewed or pose keypoints), with no competing warning |

### Pose-aware visibility (Phase 8)

With automatic visibility enabled (default in the web app; --auto-visibility on the
CLI), a pretrained YOLO11n-pose model runs on the same frame. A head counts as
visible when at least two of nose, eyes and ears have keypoint score 0.5 or more; a
torso counts as visible when both shoulders and at least one hip pass. Visibility is
only ever "seen" or "unknown", never "absent", because a low keypoint score can mean
occlusion. Pose boxes are matched to workers by IoU of at least 0.5. Keypoints also
rescue a crouching worker's helmet that falls outside the fixed head band, and
explain a helmet held in the hand rather than worn. A human visibility file still
overrides the pose result per region. Without pose, behaviour is unchanged.

Human visibility JSON remains optional in the image CLI and is bound to the exact
source hash and current boxes.
Zero workers does not establish an empty or safe scene. Detected equipment does
not prove wearing state.

## 7. Recorded video, camera and tracking

Every-frame recorded analysis decodes each processed frame, optionally resizes
the processing pixels, predicts, assesses, tracks, renders and writes video/JSONL.
The UI defaults to a bounded 300-frame preview; limit 0 requests the whole source.
A frame-limit stop is labeled as such and must not be presented as full coverage.

Efficient export produces a browser-compatible H.264 dashboard at 1280x720 or a
frame-only movie up to 1920x1080. Native export is an optional extra. Output is
silent and uses nominal constant-rate timing. Video reports identify processing
dimensions, frame-hash scope and coordinate scales back to original source pixels.

Smooth recorded review and the low-latency camera use independent source display
and selected-frame AI. A latest-frame handoff replaces stale queued candidates.
The moving source never receives boxes from a different frame; the scored pane
contains its own source frame and timestamp, and hides stale results. This is
sampled evidence rather than every-frame compliance coverage.

Tracking uses one-to-one box IoU, not faces or appearance re-identification. IDs
are session-local and can change at crossings. Default green confirmation needs
three observations spanning at least 0.2 seconds; uncertain current evidence
removes green immediately. Evidence expires after a 0.5-second gap and tracks
retire after 1.2 seconds. Transition events avoid repeated alerts per frame.

In Phase 8 a violation also needs repeated evidence before it is shown in red. When
analysis is slow (CPU laptop or laggy stream) the evidence gap and track lifetime
stretch with the measured analysis interval, up to 6 and 12 seconds, so one worker
keeps one ID. Confirmed violations are written to events.jsonl with an annotated
snapshot, at most one per track every 30 seconds. The camera command also accepts
phone (IP Webcam, DroidCam) and CCTV/DVR (RTSP over TCP) stream URLs, with passwords
masked in every saved log and summary.

Processing FPS, display FPS and playback FPS describe different measurements.
Hardware, source resolution, model input and warmup must accompany any speed
claim. Short smoke runs do not establish sustained real-time operation.

## 8. Frontend and presentation workflow

The local Streamlit frontend uses a green/navy navigation rail, a readable light
inspection canvas, explicit source modes and a consistent evidence palette.
Image results include summary counts, annotated/source-comparison tabs, filterable
worker cards and selected-file downloads. Changed source/settings hide stale
results. The included attributed sample supports repeatable rehearsal.

Project guide explains the six pipeline stages and important code entry points.
Validation reads the actual saved baseline metrics and states their limitations.
Documentation downloads support offline viva preparation. The native camera/video
dashboard shares the PPE Vision name and palette.

Camera and sampled video review now default to an embedded browser dashboard
with Start/Stop controls. An isolated headless worker publishes atomic JPEG/status
snapshots to a Streamlit fragment, with heartbeat expiry and bounded cancellation.
The camera is attached to the app host, not a remote visitor's device. Browser
refresh, source playback and AI inference have distinct rates. Optional native
windows retain Q/Esc and Tab controls.

![PPE Vision inspection workspace](../assets/ppe-vision-workspace.png)

## 9. Reliability and error handling

Input validation rejects invalid settings, unreadable files and oversized decoded
images before expensive inference. Explicit image readers avoid the installed
Ultralytics Pillow hook that can attempt HEIF package installation for a corrupt
input. Model-output validation drops malformed predictions with an audit trail
while retaining valid detections and source frames.

Image exports are staged and published as a complete directory only after all
files are saved. Video failures retain previous evidence and a failed summary;
writers, capture and logs close independently even if another cleanup step fails.
Encoder completion is checked. Odd dimensions receive at most one padding pixel
for the selected MP4 pixel format, with coordinate semantics preserved.

The camera launcher now forwards user confidence. Invalid GPU/MPS assertions
become actionable device errors. Preview/download views handle moved or missing
artifacts. A successful encoder exit alone is insufficient: preview files must
exist and be nonempty. Selected-file downloads avoid buffering every video on
each Streamlit rerun.

## 10. Verification strategy and evidence

The original 180-test suite passed before finalization. Additional regression
checks cover invalid public image settings, decoded-size guards, offline corrupt
input rejection, staged write failures, camera confidence, missing previews,
unavailable devices and expanded interface behavior.

The browser-preview update's recorded suite passes 212 tests with no skips. Actual CLI checks also
verify invalid confidence/image-size rejection and unavailable CUDA recovery.
The browser check uploads, analyzes, exports and plays a short scored H.264 clip
without a media error, in addition to image/evidence and navigation checks.

Tests use controlled geometry and fake model/camera backends to verify policy,
one-to-one ownership, temporal behavior, timing, failure cleanup and output
contracts without requiring training downloads or a physical camera. AppTest
verifies UI navigation and state. Browser checks verify real rendering and sample
inference, including a narrow viewport.

The repeatable presentation verifier checks dependencies and the automated suite,
then uses the selected weights for actual CPU image inference and an eight-frame
synthetic video. It reads the H.264 output back and verifies dimensions, frame
count, FPS, JSONL rows and exact source timestamps. Detailed current evidence is
in docs/experiments/final-readiness/verification.json and the local generated logs.

The smoke clip repeats a development validation still. It is an integration
fixture, not natural-motion or independent accuracy evidence. Current CUDA and
physical camera behavior are not established by this CPU audit.

## 11. Phase 8 measured results

All measurements use the 200 validation images or the stated photos. Because
validation shares scenes with training, they are development results.

### Automatic violation detection

The source dataset's no_helmet and no_vest boxes, discarded from the three-class
training data, give worker-level ground truth for missing PPE. Both rule sets are
scored on the same detections, so only the rules differ. Near workers are at least
80 pixels tall at the 640-pixel model input; smaller workers already go to review.

| Near workers | Original rules | Pose-aware rules |
| --- | --- | --- |
| Missing helmet caught | 0% | 85.0% (98.8% precision) |
| Missing vest caught | 0% | 87.7% (95.9% precision) |
| False violation on compliant worker (helmet / vest) | 0% / 0% | 0.5% / 1.5% |

Over all workers, including distant ones, 48.9% of missing helmets and 56.3% of
missing vests are caught. Missing PPE shown as compliant stays at 1-5%; it comes from
detector errors, not from the rules. Lowering the 80-pixel limit, a 960-pixel input
and pose on enlarged worker crops were tried and rejected because they reduced alarm
precision.

### Simulated local site conditions

The validation images were degraded to imitate local cameras and sites.

| Condition | mAP at IoU 0.5 | Near missing helmets caught | False helmet violations |
| --- | --- | --- | --- |
| Clean | 90.2% | 85% | 0.5% |
| Low-cost DVR / CCTV | 85.7% | 83% | 1.1% |
| WhatsApp forward | 89.5% | 82% | 0.0% |
| Dust haze | 87.1% | 68% | 1.1% |
| Harsh sun | 87.2% | 71% | 4.3% |
| Low light | 87.4% | 75% | 1.6% |
| Motion blur | 87.1% | 82% | 0.5% |
| Night CCTV (grey, grainy) | 52.5% | 37% | 25.9% |
| CCTV + dust + glare | 66.2% | 62% | 9.7% |

Single degradations cost under 5 points. Night CCTV removes vest colour (vest recall
23%) and produces many false helmet alarms, so night alarms must be checked by a
person.

### Real photos from Pakistan

No public PPE dataset from Pakistani sites was found. As a first real-image check, 69
freely licensed Wikimedia Commons photos of construction in Pakistan were processed:
62 workers were boxed. A team member then labelled every boxed worker (helmet and vest:
yes, no or unclear) on a page that hid the model's answers, and counted the people
without a box.

| Workers | Count | Correct status | Real violations caught | Alarms correct | Violations shown green |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near (at least 80 px tall at model input) | 20 | 75% | 12 of 16 (75%) | 12 of 13 (92%) | 0 |
| Far | 42 | 26% | 0 of 31 (sent to review) | no alarms | 0 |
| All | 62 | 41.9% | 12 of 47 (25.5%) | 12 of 13 (92.3%) | 0 |

No worker without PPE was marked green, which is the most dangerous error. The single
false alarm was a fully equipped worker cut off at the image edge. Distant workers went
to review as designed, but the labeller also counted 58 people the detector did not box
(detection recall 51.7%), almost all small figures in wide scenic photos. The sample is
small, was labelled by one person and contains only two workers wearing both items, so
it is a first independent check on local scenes rather than a final accuracy figure.
The run processed 4.3 still images per second including the pose model (Intel Core
i7-7600U CPU, 640-pixel input).

## 12. Final evaluation plan and limitations

Independent worker evaluation requires a frozen reviewer-annotated manifest of
real-camera scenes. Split by site/camera/session before sampling to avoid
near-duplicate leakage. Include distance, overlap, lighting, truncation, held
equipment and background cases. Do not tune on the final test set.

The evaluator verifies hashes and exact exclusion overlap, matches expected and
predicted people greedily by descending IoU, and includes missed/spurious workers.
It reports worker detection precision/recall, status precision/recall/F1, review
rate, confusion, accuracy on matched workers and correct status per expected
worker. Empty denominators are null. Scene independence remains reviewer-declared;
hash checks cannot prove it.

Important limits remain helmet recall, geometric wearing-state ambiguity,
tracking ID switches, variable-rate video timing, driver buffering and CPU speed.
Phase 8 measurements add three more: distant workers below about 80 pixels are not
judged, night CCTV is unreliable, and the pose model is trained on everyday people,
so heavy clothing or unusual angles push workers to review. Keypoints show that a
region is visible, not that equipment is worn correctly. Labelled footage from local
sites (phone, WhatsApp and DVR) is the next evaluation step; the field-test workflow
in docs/guides/local-site-testing.md is ready for it.
The work is ready for a software demonstration with these limits stated. It is
not a certified industrial safety system or a completed independent evaluation.

## 13. Reproduction and presentation preparation

Any Windows, macOS, Linux or Raspberry Pi machine with Python 3.10–3.13 can install the
project with one command. The installer creates a virtual environment, installs the
packages, downloads the released model (`model-v1.0` on GitHub) and accepts it only if
its SHA-256 matches, then runs a smoke test:

```bash
git clone https://github.com/basit-shahid/ppe-compliance.git
cd ppe-compliance
bash install.sh
.venv/bin/python scripts/verify_presentation.py
./run-app.sh
```

On Windows the install and start commands are
`powershell -ExecutionPolicy Bypass -File install.ps1` and `.\run-app.bat`.

Installation requires internet; runtime with local inputs does not. Keep a verified
exported video and reports as backup. Rehearse the sample, worker reasons, changed
settings, downloads, pipeline page and validation limits before presenting. The user
guide, team testing guide and developer guide are in docs/guides/.

The documentation pack contains docs/technical/pipeline.md for architecture,
docs/technical/code-walkthrough.md for code/viva preparation, docs/guides/presentation-guide.md for
the demo script and recovery steps, and
docs/report/submission-slides.md for slide content and speaker notes. Phase 8 is documented
in docs/technical/pose-aware-compliance.md and docs/guides/local-site-testing.md, with evidence in
docs/experiments/.

The prior Phase 3 report source is preserved in
docs/history/phase-3-project-report.md as historical material. The current report
supersedes its implementation status; baseline metrics remain unchanged.
