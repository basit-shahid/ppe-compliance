# Models

Model weights live here and are **not** stored in Git.

| File | What it is | How to get it |
| --- | --- | --- |
| `best.pt` | PPE detector (YOLO11n: person, helmet, vest), baseline-002-cpu, SHA-256 `c3b777f7…` | Downloaded by the installer, or from the [model-v1.0 release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0) |
| `best-baseline-001.pt` (optional) | Original Colab-trained detector, SHA-256 `42538d40…` | Same release |
| `yolo11n-pose.pt` | Pretrained Ultralytics pose model for head/torso visibility | Downloaded automatically on first use (saved in the project folder) |
| `yolo11n.pt` | Pretrained Ultralytics detector, starting point for training | Only needed to retrain; see the [developer guide](../docs/guides/developer-guide.md#6-training) |

Check a file with `sha256sum models/best.pt` (Windows: `Get-FileHash models\best.pt`).
Training evidence: [baseline-002-cpu](../docs/experiments/baseline-002-cpu/README.md) and
[baseline-001](../docs/experiments/baseline-001/).
