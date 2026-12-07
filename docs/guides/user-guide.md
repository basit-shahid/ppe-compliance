# User guide

This guide explains how to install the PPE compliance checker on a laptop or
desktop and how to use it. It covers Windows, macOS, Linux and Raspberry Pi.
Phones and tablets work as cameras or as browser screens for a computer running
the app.

> **What the result means.** The system looks for a helmet and a high-visibility
> vest on each worker it can see. **PPE detected** means only that the required
> equipment was seen. It does not mean the site is safe. Every result is decision
> support for a supervisor, not a disciplinary decision.

## 1. What you need

| | Minimum | Notes |
| --- | --- | --- |
| Computer | Windows 10/11, macOS 12+, Ubuntu 22.04+/Debian 12+, Raspberry Pi OS 64-bit (Pi 4/5) | A normal laptop CPU is enough; no graphics card needed |
| Memory and disk | 4 GB RAM, 3 GB free disk | An NVIDIA GPU install needs about 5 GB more |
| Python | 3.10, 3.11, 3.12 or 3.13 | The installer tells you if it is missing |
| Git | Any recent version | Or download the ZIP from GitHub instead |
| Model file | `best.pt`, about 5.5 MB | Downloaded automatically by the installer from the GitHub release |
| Internet | Only for installing (packages, the model and the 6 MB pose model) | Afterwards everything runs offline on your computer |

Install the missing pieces first:

- **Windows:** `winget install Python.Python.3.12 Git.Git`. If you use the
  python.org installer, tick *Add python.exe to PATH*.
- **macOS:** `xcode-select --install` (installs Git), then Python from
  python.org or `brew install python@3.12`.
- **Ubuntu, Debian or Raspberry Pi OS:**
  `sudo apt install git python3 python3-venv python3-pip libgl1 libglib2.0-0`

## 2. Install with one command

Run the command for your system. It downloads the code, creates a private Python
environment in `.venv`, installs everything, downloads the trained model from the
[project release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0),
checks its fingerprint and makes sure it runs.

**Windows (PowerShell):**

```powershell
git clone https://github.com/basit-shahid/ppe-compliance.git; cd ppe-compliance; powershell -ExecutionPolicy Bypass -File install.ps1
```

**macOS, Linux and Raspberry Pi (Terminal):**

```bash
git clone https://github.com/basit-shahid/ppe-compliance.git && cd ppe-compliance && bash install.sh
```

Without Git, download the ZIP from GitHub (**Code > Download ZIP**) and extract
it. Then run `install.bat` (double-click on Windows) or `bash install.sh` inside
the folder.

The first install takes 5 to 15 minutes, depending on your internet speed. It
finishes with lines like these:

```text
==> Step 6/6  Smoke test
    Detector loaded and ran on a test frame. Classes: helmet, person, vest
Setup finished.
```

### Installer options

Add these to the end of the install command:

| Option | Use it when |
| --- | --- |
| `--weights PATH` | You already have `best.pt` (for example, offline). It is copied to `models/best.pt`, and any existing file is kept as `best.previous.pt`. |
| `--weights-url URL` | You want to download a different model file. |
| `--no-download` | You are offline and will copy `models/best.pt` yourself. |
| `--torch cpu` / `--torch gpu` | You want to choose the PyTorch build. By default, Linux gets the smaller CPU build unless an NVIDIA GPU is found. |
| `--extras ui,analysis` | You also want the evaluation and plotting tools (`analysis`), or `docs` to rebuild the PDFs. |
| `--skip-pose` | You are offline. The pose model downloads the first time it is needed. |
| `--test` | You want to run all unit tests at the end (about 1 minute). |

The installer is safe to run again. It keeps what is already installed and only
adds what is missing. To update later, run `git pull` and then the same install
command.

The installer prints which model you have. `baseline-002-cpu` (the released
`best.pt`) matches the report's numbers exactly. `baseline-001` (Basit's original
Colab model, `best-baseline-001.pt` in the release) gives very close results.

## 3. Start the app

| System | Command | Or |
| --- | --- | --- |
| Windows | `.\run-app.bat` | Double-click `run-app.bat` |
| macOS / Linux / Pi | `./run-app.sh` | |

Your browser opens at http://127.0.0.1:8501. If it does not, open that address
yourself. To stop the app, press **Ctrl+C** in the terminal.

### Use it from a phone or tablet

```bash
./run-app.sh --lan        # Windows: .\run-app.bat --lan
```

The terminal prints an address like `http://192.168.1.20:8501`. Open it in the
phone's browser while the phone is on the **same Wi-Fi** as the computer. In
**Image** mode, the phone's upload button can take a photo with its own camera.
The computer does all the processing.

On Windows, allow Python through the firewall for *Private networks* when asked.
Use `--lan` only on a network you trust: anyone on that Wi-Fi can open the app.

## 4. Using the web app

The left sidebar has the main controls:

| Control | What it does |
| --- | --- |
| **Source** | **Image**, **Video** or **Live camera** |
| **Processing profile** | **Balanced** for everyday use. **Detail** finds smaller equipment but is slower. **Fast** gives quicker live updates but can miss small items. |
| **Automatic violation detection** | On by default. A pose model checks whether each worker's head and torso are visible. A visible head without a helmet is flagged as a violation. If the head is hidden, the result stays *review required*. |
| **Advanced settings** | Detection confidence (default 0.25), compute device (`cpu`, `0` for an NVIDIA GPU, `mps` for Apple silicon), equipment boxes and scores |
| **Workspace** | **Inspection** to analyse, **Project guide** to see how it works, **Validation** for the saved accuracy numbers |

### Check a photo

1. Choose **Source > Image**.
2. Upload a JPG, PNG or WEBP, or tick **Use the included presentation sample**.
3. Press **Analyze image**.
4. Read the result:
   - **Annotated view** tab: each worker has a coloured box. Green means PPE
     detected, amber means review required, red means potential violation.
   - **Worker evidence** tab: one card per worker explains the decision, for
     example "head visible, no helmet matched". Use the filter to show only
     violations.
   - **03 / Download evidence:** the annotated image and JSON files with every
     detection and worker decision.

### Check a recorded video

1. Choose **Source > Video** and upload an MP4, MOV, AVI or MKV (up to 200 MB).
2. Choose how to review it:
   - **Smooth live review** plays the video at normal speed while the AI checks
     selected frames. Use this for a quick look.
   - **Analyze every frame** checks every frame and then lets you download the
     annotated video. Under **Video options**, *Frame limit* is 300 frames by
     default. Set it to 0 for the whole video. A whole video takes a while on a
     CPU (about 4 frames per second on an i7 laptop).
3. Press **Start live review** or **Analyze video**. Results are saved under
   `outputs/` and can be downloaded from **03 / Download evidence**.

### Live camera

1. Choose **Source > Live camera**.
2. Set **Camera index**: `0` is usually the built-in webcam and `1` a USB or
   DroidCam camera. If you see a black frame, try another index or, on Windows,
   another **Camera backend**.
3. Press **Start live camera**, and **Stop live preview** when you are done.

The camera must be connected to the computer that runs the app. To use a phone
as the camera, see the next section.

## 5. Using the command line

The `ppe` command does the same analysis without the web page. Activate the
environment once per terminal, or call the full path (`.venv/bin/ppe` or
`.\.venv\Scripts\ppe.exe`):

```bash
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
```

| Task | Command |
| --- | --- |
| Check one photo | `ppe assess --source photo.jpg --auto-visibility` |
| Check a video and measure speed | `ppe video --source site.mp4 --auto-visibility --track` |
| Watch a video with live results | `ppe video --source site.mp4 --live-preview --auto-visibility` |
| Live webcam | `ppe webcam --camera 0 --auto-visibility --track` |
| Phone as a camera (IP Webcam app) | `ppe webcam --url http://PHONE-IP:8080/video --auto-visibility --track` |
| Site CCTV/DVR (RTSP) | `ppe webcam --url "rtsp://USER:PASS@DVR-IP:554/..." --auto-visibility --track` |
| Use a GPU | add `--device 0` (NVIDIA) or `--device mps` (Apple silicon) |
| All options | `ppe assess --help`, `ppe video --help`, `ppe webcam --help` |

In live windows, press **Q** or **Esc** to stop. Results (annotated image or
video, JSON or JSONL, and a summary) go to `outputs/`. Passwords in camera URLs
are masked as `***` in saved files.

**Phone as a camera.** Install a free IP-camera app on the phone, such as
*IP Webcam* on Android or *DroidCam* on Android or iOS. Start its server and
use the address it shows, with the phone and the computer on the same Wi-Fi.

## 6. Reading the results correctly

| Status | Meaning | What to do |
| --- | --- | --- |
| **PPE detected** (green) | Helmet and vest were seen and matched to this worker | Nothing. It does not prove the helmet is fastened or the site is safe. |
| **Review required** (amber) | The worker is too small, far away, hidden, blurred or ambiguous | A person checks the image |
| **Potential violation** (red) | Head or torso clearly visible, but no helmet or vest matched | A supervisor confirms before acting |

Known limits, measured in the [project report](../report/PPE_Project_Comprehensive_Report.pdf):

- **Distance:** workers smaller than about 80 pixels tall in the model input
  are sent to review by design.
- **Night and low-quality CCTV:** helmet detection drops to about 52% in night
  CCTV conditions, and vests are often missed. Use good lighting where possible.
- **Unusual headwear:** in the Pakistani site photo check, turbans and caps were
  not counted as helmets. Coloured caps that look like hard hats can still
  confuse the model.

## 7. Privacy and responsible use

- Use only footage you are allowed to use. For real sites, get the site's
  permission and tell workers.
- Everything runs on your computer, and nothing is uploaded. Delete footage and
  `outputs/` when you no longer need them.
- The system does not recognise faces or names, and it must not be used for
  automatic fines or punishment.

## 8. Troubleshooting

| Problem | Fix |
| --- | --- |
| `Python 3.10 or newer was not found` | Install Python (see section 1), reopen the terminal and run the installer again |
| `running scripts is disabled` (Windows) | Use the exact `powershell -ExecutionPolicy Bypass -File install.ps1` command, or double-click `install.bat` |
| `could not create .venv` (Linux) | `sudo apt install python3-venv` |
| `libGL.so.1: cannot open shared object file` | `sudo apt install libgl1 libglib2.0-0` |
| `PPE model is missing` in the app | Rerun the installer, or download `best.pt` from the [release](https://github.com/basit-shahid/ppe-compliance/releases/tag/model-v1.0) into `models/` |
| Pose model download fails | Connect to the internet once, or turn off *Automatic violation detection* |
| Everything shows *review required* | Workers are too small or far away. Use a closer photo, the **Detail** profile, or turn on automatic violation detection. |
| Camera is black or will not open | Close other apps using the camera and try indexes 0, 1, 2. On macOS, allow camera access for Terminal in *System Settings > Privacy*. |
| Phone cannot open the `--lan` address | Same Wi-Fi? Firewall allows Python? Guest or university Wi-Fi often blocks devices from reaching each other. |
| Slow on a Raspberry Pi | Use the **Fast** profile and short videos. A Pi runs much slower than a laptop. |
| Port 8501 already in use | Stop the other app, or use another port: `PPE_PORT=8502 ./run-app.sh` (Windows: `$env:PPE_PORT=8502; .\run-app.ps1`) |

For developer checks (tests, reproducing numbers, field tests), see the
[testing guide](team-testing-guide.md).
