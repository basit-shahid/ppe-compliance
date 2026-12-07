# PPE Vision presentation slides and speaker notes

Use 11 slides for an approximately 9–11 minute presentation. Team: Aizaz Noor,
Abdul Basit Shahid and Muhammad Abdullah. Do not present future work as measured.
The matching PDF is `PPE_Presentation.pdf`, built by `scripts/build_slides.py`.

## 1. PPE Vision

- Worker PPE detection and evidence review.
- Person, helmet and high-visibility vest detection.
- Local inference, understandable evidence, human review.
- Team: Aizaz Noor, Abdul Basit Shahid, Muhammad Abdullah.

Speaker note: “Our project combines a fine-tuned detector with worker ownership
rules, uncertainty handling and practical image/video review.” State the project
scope before showing results; it does not assess every workplace hazard.

## 2. The problem and our scope

- Equipment counts alone cannot explain which worker has which item.
- Crowding, distance and occlusion create uncertain evidence.
- We assist a reviewer with per-worker status and reasons.

Speaker note: A helmet held at waist level can be a correct object detection and
still fail the worker's head-region check. Explain this example in one sentence.

## 3. Data and model training

- Audited Construction-PPE derivative: 799 train / 200 validation images.
- Three prepared labels: person, helmet, vest.
- YOLO11 nano; 30 epochs; image size 640; batch 8; seed 42; Colab T4.
- Reproduced on a laptop CPU: mAP@0.5 90.2% vs 90.1%.
- First independent check: 62 real Pakistani workers labelled by the team.

Speaker note: Credit Ultralytics and distinguish our data preparation, fine-tuning
and application logic from the pretrained YOLO architecture. Mention recurring
scenes and that the included demonstration sample belongs to validation.

## 4. From pixels to a worker report

- Validate and decode the source.
- Detect boxes; reject invalid model outputs.
- Associate helmets with heads and vests with torsos.
- Apply uncertainty rules; optionally track; render and export.

Speaker note: Open the Project guide page or point to the pipeline diagram.
Each step has a separate module and can be tested independently.

## 5. Three explainable outcomes

- PPE detected: both plausible matches, no quality warning.
- Review required: weak, missing, small, cropped or ambiguous evidence.
- Potential violation: missing item where the head or torso is visible.
- Pose keypoints check visibility automatically (Phase 8).
- Hidden or unclear regions still go to review.

Speaker note: The detector threshold retains candidates; evidence acceptance is
stricter. A pretrained YOLO11n-pose model marks the head visible when two of
nose/eyes/ears are confident, and the torso when both shoulders and a hip are. Low
scores mean "unknown", never "absent". Detecting an object does not prove wearing
state.

## 6. The demonstration

- Inspect the included attributed sample with the actual model.
- Compare original/annotated views and read worker reasons.
- Change settings; rerun; download the evidence JSON.
- Show recorded output and the pipeline/validation pages.

Speaker note: Follow docs/guides/presentation-guide.md. Have an already exported MP4
available. Amber on the border-cropped sample is an intentional conservative
decision, even when helmet and vest match.

## 7. Video, camera and session tracking

- Every-frame analysis exports scored video and streaming JSONL.
- Smooth recorded/camera review separates source motion from sampled AI.
- Violations must repeat before turning red; snapshots are logged.
- Phone and CCTV/DVR streams supported; passwords masked.
- Display FPS, processing FPS and playback FPS measure different things.

Speaker note: Do not claim smooth display means inference on every frame.
Tracking is local IoU association and can switch IDs at crossings. UI video
defaults to 300 frames; limit 0 requests the whole source.

## 8. Recorded validation results

- Detector: precision 94.99%, recall 83.54%, mAP@0.5 90.08%.
- Helmet recall is weakest: 76.53%.
- Near workers, missing helmet caught: 0% before, 85.0% with pose.
- Missing vest caught: 0% before, 87.7% with pose; false alarms about 1%.

Speaker note: Explain precision as false-positive control, recall as missed-object
coverage, and mAP as detection precision/recall aggregated over classes and IoU
criteria. The violation numbers use the dataset's own no_helmet/no_vest labels on
workers at least 80 px tall; both rule sets are scored on the same detections.
These are development results because validation shares scenes with training.

## 9. Local Pakistani site conditions

- Cheap CCTV, WhatsApp, dust, sun, low light, blur: under 5 points lost.
- Night CCTV: mAP@0.5 falls from 90.2% to 52.5%; alarms need human checking.
- 62 labelled Pakistani workers: 12 of 13 alarms correct, 75% caught (near).
- No worker without PPE shown green; distant workers go to review.

Speaker note: The first two bullets are simulated degradations of validation
images. The photos are freely licensed Wikimedia Commons images, labelled by one
team member without seeing the model's answers. It is a small first check: 20 near
workers, mostly scenic photos, one labeller. Distant workers go to review by design,
and many very small background people were not boxed.

## 10. Reliability and verification

- 253 automated tests: geometry, pose rules, tracking, failure cleanup.
- UI checks cover navigation, uploads, retained results and launch settings.
- Actual CPU weights pass image and H.264 video integrity smoke checks.
- Oversized/corrupt inputs and missing outputs produce actionable errors.

Speaker note: Show the dated verification JSON. Software tests establish behavior
and integration; they do not establish independent real-world accuracy. Physical
camera and sustained performance need a separate host rehearsal.

## 11. Limits, next work and conclusion

- Labelled local site footage is the next evaluation step.
- Distant workers and night CCTV remain weak points.
- Fine-tune on local images; benchmark sustained speed on target hardware.
- Deliverable: an explainable, locally runnable PPE review prototype.

Speaker note: Finish with what works and what is measured. Invite questions about
the detection/ownership distinction, status priority, video timing and code flow.
Prepare with docs/technical/code-walkthrough.md rather than memorizing unsupported claims.
