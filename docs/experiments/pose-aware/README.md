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

**Model used for the recorded files:** final `best.pt` of
[baseline-002-cpu](../baseline-002-cpu/) (30 epochs, validation mAP50 0.902, SHA-256
`c3b777f7…`), a CPU reproduction of baseline-001 with identical settings. Scored with the
code merged in PR #1 (including the CodeRabbit follow-up). To check with Basit's
original baseline-001 weights, re-run the command above and compare.

Validation shares scenes with training (see the dataset audit), so treat these as
development results; the independent result comes from `scripts/field_test.py` on
local footage.
