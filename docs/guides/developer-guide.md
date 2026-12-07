# Developer guide

This guide is for team members who change the code, retrain the model or reproduce
the reported numbers. To install and use the app, see the [user guide](user-guide.md).

Commands use Linux/macOS paths (`.venv/bin/...`). On Windows use
`.\.venv\Scripts\python.exe` and `.\.venv\Scripts\ppe.exe`.

## 1. Environment

The installer (`install.sh`, `install.ps1`) is the recommended setup. To set up by hand:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# Optional, CPU-only PyTorch (smaller download on machines without an NVIDIA GPU):
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[ui]"
.venv/bin/ppe --help
```

Optional extras in `pyproject.toml`:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `ui` | Streamlit, imageio-ffmpeg | The web app |
| `analysis` | pandas, matplotlib | Evaluation plots |
| `docs` | reportlab | Rebuilding the report and slide PDFs |
| `notebook` | Jupyter client tools | `scripts/check_video_notebook.py` |
| `qa` | websockets | `scripts/check_workspace_browser.py` |

Model weights are not stored in Git. Download `best.pt` from the
[release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0) into
`models/`, or run the installer. The pose model `yolo11n-pose.pt` downloads
automatically from Ultralytics the first time it is used.

## 2. Code layout

| Module (`src/ppe_compliance/`) | Responsibility |
| --- | --- |
| `detector.py` | Loads YOLO weights, runs detection, validates boxes |
| `association.py` | Matches helmets to head regions and vests to torso regions |
| `pose.py` | Uses YOLO11n-pose keypoints to decide whether the head and torso are visible |
| `compliance.py` | Turns matches and visibility into the three statuses with reasons |
| `tracking.py` | Session-local worker IDs, confirmed status changes, violation events |
| `rendering.py`, `playback.py`, `video_export.py` | Overlays, worker cards, monitor dashboard, playback and H.264 export |
| `video_pipeline.py`, `live_pipeline.py`, `recorded_preview.py` | Recorded video, webcam/stream and smooth-review pipelines |
| `cli.py` | The `ppe` command (`detect`, `assess`, `video`, `webcam`) |
| `interface.py`, `workspace.py`, `browser_preview.py`, `preview_ui.py` | Helpers for the Streamlit app in `app/` |
| `evaluation.py`, `benchmark.py` | Frozen-manifest evaluation and speed benchmarks |

The [pipeline](../technical/pipeline.md) and [code walkthrough](../technical/code-walkthrough.md)
explain the logic step by step.

## 3. Command-line reference

| Command | Purpose |
| --- | --- |
| `ppe detect --source IMG` | Raw detections only (annotated image + `detections.json`) |
| `ppe assess --source IMG --auto-visibility` | Worker statuses (`compliance.json`) |
| `ppe video --source VID --auto-visibility --track` | Every-frame analysis and export (`annotated.mp4`, `frames.jsonl`, `summary.json`, `events.jsonl`) |
| `ppe video --source VID --live-preview` | Original-speed playback with sampled AI results |
| `ppe webcam --camera 0 --auto-visibility --track` | Live camera; `--url` for phone or RTSP streams |

Useful options:

- `--device cpu|0|mps`: CPU, NVIDIA GPU 0 or Apple silicon.
- `--image-size 416`: faster, but small equipment may be missed (default 640).
- `--confidence 0.25`: detection threshold.
- `--rules configs/compliance.example.yaml`: override the association rules.
- `--low-latency`: newest-frame camera capture with separate live and analysed panes.
- `--record`: save analysed live frames.
- `--max-frames N`, `--duration S`: bounded runs.
- `--play`: play the finished video. `--preview`: show frames as they are processed.

Without `--auto-visibility`, missing equipment always goes to review, as in the
original Phase 4 rules. The web app turns automatic visibility on by default.
Every run writes into a new folder under `outputs/`.

## 4. Tests

```bash
.venv/bin/python -m unittest discover -s tests          # full suite, about 20 s
.venv/bin/python -m unittest tests.test_pose            # one module
.venv/bin/python scripts/verify_presentation.py         # real-model end-to-end rehearsal
```

Most tests use mocked detections and need neither weights nor a network. Add a test
with every change to geometry, association, rules or file handling.
`tests/README.md` describes what each test file covers.

## 5. Dataset preparation

The training source is **Ultralytics Construction-PPE (November 2026)**, CC BY 4.0.
Its 12 classes are remapped to three:

| Class | Source ID | Prepared ID |
| --- | ---: | ---: |
| person | 5 | 0 |
| helmet | 0 | 1 |
| vest | 2 | 2 |

One reviewed training image is excluded, leaving 799 training and 200 validation
images. See the [dataset audit](../technical/dataset-audit.md) and
[attribution](../technical/dataset-attribution.md).

```bash
.venv/bin/python scripts/prepare_dataset.py --source data/raw/construction-ppe \
    --exclusions configs/dataset-exclusions.json --destination data/processed/ppe-three-class
cp data/processed/ppe-three-class/dataset.yaml configs/dataset.yaml
```

The script refuses to overwrite an existing destination. `configs/dataset.yaml`
contains machine-specific paths and is ignored by Git.

## 6. Training

- **Free Colab GPU** (how baseline-001 was trained): follow the
  [Colab training guide](colab-training.md). `scripts/build_colab.py` builds the
  notebook and its matching upload bundle.
- **Local CPU** (how baseline-002-cpu was reproduced; it takes several hours on a laptop CPU):
  see [baseline-002-cpu](../experiments/baseline-002-cpu/README.md) for the exact arguments.
- **Any GPU machine:** `yolo detect train cfg=configs/training.example.yaml` after
  checking the paths.

Record every run in [`docs/experiments/experiments.csv`](../experiments/experiments.csv)
with its own folder under `docs/experiments/`.

## 7. Reproducing the reported numbers

| Result | Command | Compare with |
| --- | --- | --- |
| Detector mAP | `yolo detect val model=models/best.pt data=configs/dataset.yaml` | [baseline-002-cpu](../experiments/baseline-002-cpu/) |
| Worker violations | `python scripts/evaluate_violations.py --source data/raw/construction-ppe --weights models/best.pt --output outputs/violation-eval` | [pose-aware](../experiments/pose-aware/) |
| Site conditions | `python scripts/site_conditions_benchmark.py --weights models/best.pt --output outputs/site-conditions --violations` | [site-conditions](../experiments/site-conditions/) |
| Pakistani field check | `python scripts/field_test.py run …`, then `label` and `score` | [field-wikimedia-pakistan](../experiments/field-wikimedia-pakistan/) |

The released `best.pt` reproduces these numbers exactly. Basit's original
`best-baseline-001.pt` gives results within about 2 points
([comparison](../experiments/pose-aware/baseline-001-model/README.md)).

## 8. Rebuilding the report and slides

```bash
.venv/bin/python -m pip install -e ".[docs]"
.venv/bin/python scripts/build_project_report.py   # docs/report/project-report.md -> PDF
.venv/bin/python scripts/build_slides.py           # docs/report/submission-slides.md -> PDF
```

Edit the Markdown sources, not the PDFs. The slide builder puts each bullet on a
single line, so keep bullets short.

## 9. Contribution workflow

1. Create a branch from `main` (`feature/<topic>`).
2. Keep data, weights and outputs out of Git: `.gitignore` already covers them.
3. Run the tests before pushing, then open a pull request for review.
4. Never present a planned result as measured. Every number in the README or report
   needs evidence under `docs/experiments/`.
