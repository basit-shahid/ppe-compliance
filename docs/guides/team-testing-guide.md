# Team testing guide

A step-by-step checklist for team members (Aizaz, Basit, Abdullah) to install the
project on their own laptop or PC, confirm everything works and test it live. Each step
says what you should see. If a step fails, look at [Troubleshooting](#troubleshooting).

| Step | What it checks | Time |
| --- | --- | --- |
| [1. Install](#1-install) | Code, packages and model are in place | 10–15 min (first time) |
| [2. Automated tests](#2-run-the-automated-tests) | All logic works on your machine | 1 min |
| [3. Web app](#3-test-the-web-app) | Photos and videos are analysed correctly | 5 min |
| [4. Live camera](#4-test-live-with-a-webcam-or-phone) | Webcam and phone camera | 10 min |
| [5. Full rehearsal](#5-run-the-full-rehearsal) | End-to-end check with the real model | 1 min |
| [6. Reproduce numbers](#6-optional-reproduce-the-reported-numbers) | Optional: report results match | about 45 min |

## 1. Install

**First time.** Install Python 3.10–3.13 and Git if you do not have them. The
[user guide](user-guide.md#1-what-you-need) has the commands. Then open a terminal
in the folder where you keep projects and run:

Windows (PowerShell):

```powershell
git clone https://github.com/basit-shahid/ppe-compliance.git; cd ppe-compliance; powershell -ExecutionPolicy Bypass -File install.ps1
```

macOS / Linux:

```bash
git clone https://github.com/basit-shahid/ppe-compliance.git && cd ppe-compliance && bash install.sh
```

**Already cloned.** Update the code and rerun the installer:

```bash
git checkout main
git pull
bash install.sh          # Windows: powershell -ExecutionPolicy Bypass -File install.ps1
```

**Expected:** the installer finishes with:

```text
    models/best.pt  sha256 c3b777f721e7...  (baseline-002-cpu (matches the Phase 8 numbers exactly))
==> Step 6/6  Smoke test
    Detector loaded and ran on a test frame. Classes: helmet, person, vest
Setup finished.
```

The model is downloaded from the project's
[GitHub release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0).
If your network blocks the download, get `best.pt` from a teammate and run the
installer with `--weights PATH/TO/best.pt`.

## 2. Run the automated tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Windows: `.\.venv\Scripts\python.exe -m unittest discover -s tests`

**Expected:** the last lines read `Ran … tests` and then `OK`. Any `FAILED` line
must be fixed before a demo.

## 3. Test the web app

Start it with `./run-app.sh` (Windows: `.\run-app.bat`). The browser opens at
<http://127.0.0.1:8501>.

1. **Sample photo:** choose **Image**, tick **Use the included presentation sample**
   and press **Analyze image**. You should see boxes around the workers and worker
   cards with reasons.
2. **Violation:** upload a clear photo of a worker without a helmet. That worker
   should be red, **potential violation**, with "no helmet detected although the
   head is visible".
3. **Uncertain case:** upload a photo with a very distant or half-hidden worker. That
   worker should be amber, **review required**, not red.
4. **Video:** choose **Video**, upload a short MP4 and press **Start live review**.
   The video plays and the worker results update beside it.
5. Turn off **Automatic violation detection** in the sidebar and analyse again.
   Missing equipment should now show as review instead of violation. This is the
   original, more cautious behaviour.

Stop the app with **Ctrl+C** in the terminal.

## 4. Test live with a webcam or phone

**Laptop webcam (web app).** Choose **Live camera**, keep **Camera index** at 0 and
press **Start live camera**. Stand in front of the camera with and without a cap or
helmet. If the picture is black, try index 1 or close other apps that use the camera.

**Laptop webcam (command line).**

```bash
.venv/bin/ppe webcam --camera 0 --auto-visibility --track
```

A window opens. Press **Q** or **Esc** to stop. The results are saved under `outputs/`.

**Phone as a camera.** Install *IP Webcam* (Android) or *DroidCam* (Android/iOS).
Connect the phone and the laptop to the same Wi-Fi, start the app's server and use the
address it shows:

```bash
.venv/bin/ppe webcam --url http://PHONE-IP:8080/video --auto-visibility --track
```

**Phone as the screen.** Run `./run-app.sh --lan` and open the printed address in the
phone's browser. You can then take a photo with the phone and analyse it.

**Site CCTV/DVR** (only with the site's permission): see
[local site testing](local-site-testing.md#3-live-phone-camera-or-site-cctv) for RTSP addresses.

## 5. Run the full rehearsal

```bash
.venv/bin/python scripts/verify_presentation.py
```

**Expected:** the last line is `PASSED: outputs/presentation-…/verification.json`.
This checks the dependencies, the automated tests, and real image and video inference
with the model. It does not use a camera.

## 6. Optional: reproduce the reported numbers

These need the Construction-PPE dataset in `data/raw/construction-ppe`. The
[developer guide](developer-guide.md#5-dataset-preparation) explains how to get it.

```bash
.venv/bin/python scripts/evaluate_violations.py --source data/raw/construction-ppe --weights models/best.pt --output outputs/violation-eval
.venv/bin/python scripts/site_conditions_benchmark.py --weights models/best.pt --output outputs/site-conditions --violations
```

Compare `outputs/violation-eval/violation-metrics.md` with
[the recorded result](../experiments/pose-aware/violation-metrics.md). With the released
`best.pt` the numbers match exactly.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `Python 3.10 or newer was not found` | Install Python, reopen the terminal and run the installer again |
| `running scripts is disabled` (Windows) | Use the exact `powershell -ExecutionPolicy Bypass -File install.ps1` command, or double-click `install.bat` |
| `models/best.pt is missing` | Download `best.pt` from the [release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0) and rerun the installer with `--weights PATH/TO/best.pt` |
| Pose model download fails | Connect to the internet once. It downloads `yolo11n-pose.pt` the first time it is needed |
| `No module named streamlit` | Rerun the installer, which installs the web app packages |
| A test fails after `git pull` | Rerun the installer (dependencies may have changed), then run the tests again |
| Everything shows *review required* | The workers are too small. Use a closer photo or the **Detail** profile, and keep automatic violation detection on |
| Camera window is black | Try `--camera 1`. On Windows also try `--camera-backend dshow`. Close Zoom, Teams and other camera apps |
| Phone stream does not open | Same Wi-Fi? Open the phone's address in the laptop's browser first. Guest or university Wi-Fi often blocks devices from reaching each other |

More help: the [user guide troubleshooting table](user-guide.md#8-troubleshooting).
