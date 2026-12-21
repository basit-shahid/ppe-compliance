# PPE Vision: Worker PPE Compliance Detection

[Run the four-minute live demo](docs/demo/README.md) with a crew photo, three real clips and a narrated walkthrough. The inspection summary offers CSV and Excel downloads alongside the JSON evidence.

PPE Vision checks construction-site photos, videos and live cameras for **hard hats**
and **high-visibility vests**, **worker by worker**. A fine-tuned YOLO11 detector
finds people, helmets and vests. Our rule layer then matches each item to the worker
wearing it and gives every worker one of three statuses:

| Status | Meaning |
| --- | --- |
| 🟢 **PPE detected** | Helmet and vest seen and matched to this worker |
| 🟠 **Review required** | Worker too small, hidden, blurred or ambiguous: a person should check |
| 🔴 **Potential violation** | Head or torso clearly visible, but no helmet or vest matched |

Everything runs locally on an ordinary laptop CPU. Nothing is uploaded and no paid
API is used. Results are **decision support for a supervisor**, not proof of safety
and not a disciplinary decision.

![PPE Vision inspection workspace](docs/assets/ppe-vision-workspace.png)

**Semester AI project.** Team: **Aizaz Noor**, **Abdul Basit Shahid**, **Muhammad Abdullah**.
[Project report (PDF)](docs/report/PPE_Project_Comprehensive_Report.pdf) ·
[Presentation (PDF)](docs/report/PPE_Presentation.pdf)

## Quick start

You need Python 3.10–3.13 and Git ([details](docs/guides/user-guide.md#1-what-you-need)).
One command clones the project, installs everything and downloads the trained model
from the [project release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0).

**Windows (PowerShell)**

```powershell
git clone https://github.com/basit-shahid/ppe-compliance.git; cd ppe-compliance; powershell -ExecutionPolicy Bypass -File install.ps1
```

**macOS / Linux / Raspberry Pi**

```bash
git clone https://github.com/basit-shahid/ppe-compliance.git && cd ppe-compliance && bash install.sh
```

**Start the app:** run `.\run-app.bat` on Windows or `./run-app.sh` elsewhere, then
open <http://127.0.0.1:8501>. Add `--lan` to open the app from a phone on the same Wi-Fi.

**Command line:**

```bash
.venv/bin/ppe assess --source photo.jpg --auto-visibility        # one photo
.venv/bin/ppe video  --source site.mp4 --auto-visibility --track  # a recorded video
.venv/bin/ppe webcam --camera 0 --auto-visibility --track         # live webcam (Q to stop)
```

On Windows use `.\.venv\Scripts\ppe.exe` instead of `.venv/bin/ppe`.

## Documentation

| I want to… | Read |
| --- | --- |
| Install and use the app or command line | [User guide](docs/guides/user-guide.md) |
| Check the project on my laptop as a team member | [Team testing guide](docs/guides/team-testing-guide.md) |
| Run the live demo for the presentation | [Presentation guide](docs/guides/presentation-guide.md) |
| Test with a phone camera, CCTV or our own site photos | [Local site testing](docs/guides/local-site-testing.md) |
| Prepare data, retrain or use every CLI option | [Developer guide](docs/guides/developer-guide.md) |
| Understand how it works | [Pipeline](docs/technical/pipeline.md) · [Code walkthrough](docs/technical/code-walkthrough.md) · [Pose-aware rules](docs/technical/pose-aware-compliance.md) |
| See all documents | [Documentation index](docs/README.md) |

## How it works

```text
Image / video / webcam / phone or CCTV stream
        │
        ▼
Fine-tuned YOLO11n detector ──► person, helmet, vest boxes
        │
        ▼
YOLO11n-pose (optional) ──► is each worker's head / torso actually visible?
        │
        ▼
Worker-to-PPE association (geometry: helmet in head region, vest on torso)
        │
        ▼
Compliance rules ──► PPE detected / review required / potential violation + reasons
        │
        ▼
Annotated image or video, worker cards, JSON evidence, optional tracking and snapshots
```

The deep-learning parts are the fine-tuned detector and the pretrained pose model. The
association and compliance rules are explainable application code. A missing detection
alone never counts as a violation: the worker must be clearly visible first.

## Results

All numbers are real measurements; the details and limits are in the
[report](docs/report/PPE_Project_Comprehensive_Report.pdf).

**Detector** (Ultralytics Construction-PPE validation set, 200 images):

| Model | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: |
| YOLO11n, 30 epochs, 640 px, Colab GPU ([baseline-001](docs/experiments/baseline-001/)) | 90.1% | 71.2% |
| Same settings retrained on a laptop CPU ([baseline-002-cpu](docs/experiments/baseline-002-cpu/), released model) | 90.2% | 71.9% |

**Worker-level violations** (workers at least 80 px tall at the 640 px model input;
[details](docs/experiments/pose-aware/)):

| | Missing helmet | Missing vest |
| --- | ---: | ---: |
| Violations caught | 85.0% | 87.7% |
| Alarms that were correct | 98.8% | 95.9% |
| Workers wearing the item wrongly flagged | 0.5% | 1.5% |

**Real Pakistani photos** (62 workers from 69 Wikimedia Commons photos, labelled by
a team member without seeing the model's answers; [details](docs/experiments/field-wikimedia-pakistan/)):
for near workers, 12 of 16 real violations were caught and 12 of 13 alarms were
correct. **No worker without PPE was marked green.** All distant workers went to review.

**Site conditions** ([details](docs/experiments/site-conditions/)): WhatsApp compression,
dust, harsh sun, low light, blur and cheap daytime CCTV cost 0.7–4.4 mAP points.
Night CCTV drops mAP@0.5 to 52.5%, so night alarms must be checked by a person.

**Speed:** about 4.3 images per second including the pose model on an Intel Core
i7-7600U laptop CPU, with no GPU.

## Limitations

- Validation images share scenes with training data, so detector numbers are
  development results. The independent field check is small (62 workers, one labeller).
- Distant workers (under about 80 px) are sent to review by design, and many very
  small background people are not detected at all.
- Night and low-quality CCTV reduce accuracy sharply.
- A detected helmet does not prove it is fastened. The system covers helmets and vests only.

## Project structure

```text
ppe-compliance/
├── src/ppe_compliance/   # Detection, association, compliance rules, pose, tracking, video, UI helpers
├── app/                  # Streamlit web app (PPE Vision) and its sample image
├── tests/                # Unit and integration tests (unittest)
├── scripts/              # Installer, evaluation, field test, dataset preparation, PDF builders
├── configs/              # Example dataset, training, rule and evaluation configurations
├── notebooks/            # Google Colab training and GPU video notebooks
├── docs/
│   ├── guides/           # User, team testing, presentation, site testing, developer guides
│   ├── technical/        # Pipeline, code walkthrough, pose rules, dataset audit and attribution
│   ├── report/           # Final report and slides (PDF + editable Markdown)
│   ├── experiments/      # Recorded metrics and evidence for every reported number
│   ├── assets/           # Figures used in the README and report
│   └── history/          # Phase-by-phase development notes (archived)
├── data/  models/  outputs/   # Local only, ignored by Git (see each README)
├── install.sh · install.ps1 · install.bat   # One-command setup
└── run-app.sh · run-app.ps1 · run-app.bat   # Start the web app
```

## Testing

```bash
.venv/bin/python -m unittest discover -s tests         # all automated tests
.venv/bin/python scripts/verify_presentation.py        # end-to-end check with the real model
```

## Credits and licence

- Detector and pose models: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Training data: [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/)
  (CC BY 4.0, © Ultralytics), remapped to person, helmet and vest; see
  [dataset attribution](docs/technical/dataset-attribution.md).
- Field photos: Wikimedia Commons contributors, licences per file in
  [attribution.csv](docs/experiments/field-wikimedia-pakistan/attribution.csv). They are not redistributed here.

This project's code is released under the [GNU AGPL-3.0](LICENSE), the same licence as
Ultralytics YOLO. Use only footage you are permitted to record, and inform the workers.
The system does not identify people and must not be used for automatic punishment.
