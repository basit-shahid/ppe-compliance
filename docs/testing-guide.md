# Testing guide for team members

How to check the project on your own computer after pulling the latest `main`.
Commands are for Windows PowerShell from the project folder; Linux/macOS
equivalents use `.venv/bin/...` instead of `.\.venv\Scripts\...`.

| Step | What it checks | Time |
| --- | --- | --- |
| 1-3 | Code, packages and model weights are in place | 5-10 min |
| 4 | All automated tests pass | 1 min |
| 5 | Web app works, including automatic violations | 5 min |
| 6 | Command line, webcam and phone camera | 10 min |
| 7 | Documented numbers can be reproduced (optional) | ~45 min on CPU |
| 8 | Your own site photos/videos (field test) | depends on footage |

## 1. Get the latest code

```powershell
git checkout main
git pull
```

First time instead: `git clone https://github.com/basit-shahid/ppe-compliance.git`
and create the environment with `python -m venv .venv` (see the README *Setup*).

## 2. Install the project and the web app

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ui]"
.\.venv\Scripts\ppe.exe --help
```

## 3. Put the model weights in place

Weights are not stored in Git (`*.pt` is ignored). Copy one detector file to
`models/best.pt`:

| Option | File | Effect |
| --- | --- | --- |
| Original Colab model (baseline-001) | SHA-256 starts `42538d40...` | Very close to the documented results, not identical |
| CPU reproduction (baseline-002-cpu) | SHA-256 starts `c3b777f7...` | Exactly the documented Phase 8 numbers |

Ask the teammate who has the file to share it (about 5.5 MB). Check the hash with
`Get-FileHash models\best.pt` (PowerShell) or `sha256sum models/best.pt` (Linux).

The pose model `yolo11n-pose.pt` (about 6 MB) downloads to `models/` automatically
on first use, so the first run needs internet.

## 4. Run the automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Expected: `Ran 247 tests ... OK` (the count grows as tests are added; any `FAILED`
line needs fixing before a demo). For a fuller rehearsal including real CPU image
and video inference, run `scripts/verify_presentation.py`.

## 5. Try the web app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

- In the sidebar, check that **Automatic violation detection** is on.
- Upload a photo of a worker without a helmet whose head is clearly visible: the
  worker should be shown as **NO HELMET** (potential violation).
- Upload a photo where the head is hidden or the worker is far away: the result
  should be **review required**, not a violation.
- Analyze a short video: confirmed violations appear in the snapshot gallery
  under the video results.

## 6. Command line, webcam and phone camera

```powershell
.\.venv\Scripts\ppe.exe assess --source photo.jpg --auto-visibility
.\.venv\Scripts\ppe.exe video --source clip.mp4 --track --auto-visibility
.\.venv\Scripts\ppe.exe webcam --camera 0 --low-latency --track --auto-visibility
```

Phone as camera: install **IP Webcam** (Android), connect the phone and laptop to the
same Wi-Fi, start the server in the app and use the address it shows:

```powershell
.\.venv\Scripts\ppe.exe webcam --url http://PHONE-IP:8080/video --track --auto-visibility
```

Site CCTV/DVR (RTSP) URLs are in [local-site-testing.md](local-site-testing.md).
Note the speed printed in the summary and the laptop model when reporting results.

## 7. Reproduce the documented numbers (optional)

Download and extract the Construction-PPE archive into `data/raw/construction-ppe/`
(link and checks in [dataset-audit.md](dataset-audit.md)), then:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_violations.py --source data/raw/construction-ppe --weights models/best.pt --output outputs/violation-eval
.\.venv\Scripts\python.exe scripts/site_conditions_benchmark.py --weights models/best.pt --output outputs/site-conditions --violations
```

Compare `outputs/violation-eval/violation-metrics.md` and
`outputs/site-conditions/site-conditions.md` with
[experiments/pose-aware/](experiments/pose-aware/) and
[experiments/site-conditions/](experiments/site-conditions/). With the
baseline-002-cpu weights the numbers should match; with other weights they will
differ slightly. Each command refuses to overwrite an existing output folder.

## 8. Field test on your own photos and videos

Put footage (with the site's permission) in a folder such as `data/field/my-site/`
(ignored by Git), then:

```powershell
.\.venv\Scripts\python.exe scripts/field_test.py run --input data/field/my-site --output outputs/field/my-site
```

Run `scripts/field_test.py label --run outputs/field/my-site`, open `outputs/field/my-site/label.html`,
answer every worker (yes / no / unclear) and the missed-worker count per photo, press
**Download labels** and copy the two CSV files into `outputs/field/my-site`. Then:

```powershell
.\.venv\Scripts\python.exe scripts/field_test.py score --run outputs/field/my-site
```

Labelling rules and the collection checklist are in
[local-site-testing.md](local-site-testing.md).

## If something goes wrong

| Problem | Fix |
| --- | --- |
| `models/best.pt` not found / weights rejected | Copy a three-class PPE detector to `models/best.pt` (step 3) |
| Pose model download fails | Connect to the internet once, or copy `yolo11n-pose.pt` into `models/` |
| `No module named streamlit` | Run step 2 with `".[ui]"` |
| Phone stream does not open | Same Wi-Fi, server started in the app, URL ends in `/video`, firewall allows it |
| Everything is "review required" | Check the automatic violation toggle (app) or `--auto-visibility` (CLI); distant workers under about 80 px always go to review |
