# Pose-aware violation experiment

Command:

```bash
python scripts/evaluate_violations.py --source data/raw/construction-ppe \
    --weights models/best.pt --output outputs/violation-eval
```

Data: Construction-PPE validation split (200 images, not used for training).
Ground truth: the source `no_helmet` / `no_vest` (missing) and `helmet` / `vest`
(present) boxes centred in each annotated person's head / torso band.
Both rule sets are scored on the **same detections**, so only the rules differ.

**Model used for the recorded files:** `best.pt` of `baseline-002-cpu` (best epoch 16 of a run
stopped at epoch 17/30; validation mAP50 0.888, SHA-256 `9fc29c9c1236903e…`), a CPU reproduction
of baseline-001 with identical settings (YOLO11n, 640, batch 8, seed 42), used while the
documented `models/best.pt` was unavailable. Scored with the code merged in PR #1
(including the CodeRabbit follow-up).
Re-run the command above with the final weights and replace these files.

Validation shares scenes with training (see the dataset audit), so treat these as
development results; the independent result comes from `scripts/field_test.py` on
local footage.
