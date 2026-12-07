# Scripts

Run every script from the repository root with the project environment, for example
`.venv/bin/python scripts/<name>.py --help` (Windows: `.\.venv\Scripts\python.exe`).

## Setup

| Script | Purpose |
| --- | --- |
| `bootstrap.py` | Does the work behind `install.sh` / `install.ps1`: installs packages, downloads and checks the model, runs a smoke test |

## Evaluation and testing

| Script | Purpose |
| --- | --- |
| `verify_presentation.py` | End-to-end rehearsal: dependencies, the test suite, and real CPU image and video inference with `models/best.pt`. Writes `outputs/presentation-*/verification.json` |
| `evaluate_violations.py` | Worker-level violation recall/precision on the validation set, original vs pose-aware rules |
| `site_conditions_benchmark.py` | Detector and violation accuracy under nine simulated Pakistani site conditions |
| `field_test.py` | Field test on your own photos/videos: `run`, then `label` (blind labelling page), then `score` |
| `evaluate_workers.py` | Worker-level evaluation from a frozen manifest (`configs/evaluation.example.json`) |
| `cross_dataset_eval.py` | Detector evaluation on a second dataset with a class mapping |
| `check_workspace_browser.py` | Optional browser check of a running web app (needs `.[qa]`) |

## Data and training

| Script | Purpose |
| --- | --- |
| `prepare_dataset.py` | Converts Construction-PPE to the three project classes; never overwrites |
| `make_video_sample.py` | Builds a short synthetic video from validation stills for pipeline tests |
| `build_colab.py` | Builds the Colab training notebook and its matching upload bundle |
| `build_video_colab.py`, `check_video_notebook.py` | Build and locally execute the Colab GPU video notebook |

## Documents

| Script | Purpose |
| --- | --- |
| `build_project_report.py` | `docs/report/project-report.md` → `PPE_Project_Comprehensive_Report.pdf` (needs `.[docs]`) |
| `build_slides.py` | `docs/report/submission-slides.md` → `PPE_Presentation.pdf` (needs `.[docs]`) |

Commands with all arguments are in the [developer guide](../docs/guides/developer-guide.md).
