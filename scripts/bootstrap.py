"""One-step environment setup for the PPE compliance project.

Called by install.sh (Linux/macOS/Raspberry Pi) and install.ps1 (Windows),
which create the .venv first and then run this file with the .venv Python.
It only uses the standard library until the packages are installed.

Steps:
  1. upgrade pip
  2. install PyTorch (CPU build on Linux without an NVIDIA GPU, to avoid a
     ~2 GB CUDA download on laptops and small boards)
  3. install this project with the web-app extras
  4. put the PPE detector weights at models/best.pt (copied with --weights, or
     downloaded from the project's GitHub Release) and check their SHA-256
  5. download the pose model used for automatic visibility checks
  6. smoke-test: load the detector and run it on a blank frame
  7. optionally run the unit tests
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "best.pt"
POSE_WEIGHTS = "yolo11n-pose.pt"
KNOWN_WEIGHTS = {
    "c3b777f721e770ed85cf1a7477183c9f79e781c57c6ab3b6ce7beeb06c6c45d5":
        "baseline-002-cpu (matches the Phase 8 numbers exactly)",
    "42538d40127ef78117cfade974369bf8ae993182442232b8faf670fd4cbc1448":
        "baseline-001 Colab model (results very close, not identical)",
}
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# Published model (GitHub Release). Downloads from here must match this hash.
RELEASE_WEIGHTS_URL = "https://github.com/basit-shahid/ppe-compliance/releases/download/model-v1.0/best.pt"
RELEASE_WEIGHTS_SHA256 = "c3b777f721e770ed85cf1a7477183c9f79e781c57c6ab3b6ce7beeb06c6c45d5"


def say(message: str) -> None:
    print(f"\n==> {message}", flush=True)


def pip(*args: str) -> None:
    command = [sys.executable, "-m", "pip", *args]
    print("   ", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def torch_installed() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def install_torch(mode: str) -> None:
    if torch_installed():
        print("    PyTorch already installed; keeping it.")
        return
    system = platform.system()
    if mode == "auto":
        mode = "gpu" if has_nvidia_gpu() else "cpu"
    if system == "Linux" and mode == "cpu":
        print("    No NVIDIA GPU found (or --torch cpu): using the smaller CPU-only build.")
        pip("install", "torch", "torchvision", "--index-url", TORCH_CPU_INDEX)
    else:
        # Windows and macOS PyPI wheels already fit the machine (CPU on Windows,
        # Apple GPU support on macOS). Linux + NVIDIA gets the default CUDA build.
        pip("install", "torch", "torchvision")


def place_weights(weights: str | None, weights_url: str | None) -> bool:
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if weights:
        source = Path(weights).expanduser().resolve()
        if not source.is_file():
            sys.exit(f"ERROR: --weights file not found: {source}")
        if source != WEIGHTS.resolve():
            if WEIGHTS.exists():
                backup = WEIGHTS.with_name("best.previous.pt")
                shutil.copy2(WEIGHTS, backup)
                print(f"    Existing models/best.pt saved as {backup.name}")
            shutil.copy2(source, WEIGHTS)
            print(f"    Copied {source} -> models/best.pt")
    elif weights_url:
        if WEIGHTS.exists():
            print("    models/best.pt already exists; not downloading again.")
        else:
            download_weights(weights_url)
    if not WEIGHTS.exists():
        print("    WARNING: models/best.pt is missing. The app cannot analyse anything without it.\n"
              f"    Download best.pt (about 5.5 MB) from {RELEASE_WEIGHTS_URL}\n"
              "    and rerun the installer with --weights PATH/TO/best.pt (or copy it to models/best.pt).")
        return False
    digest = sha256(WEIGHTS)
    label = KNOWN_WEIGHTS.get(digest, "unknown file: not one of the documented models")
    print(f"    models/best.pt  sha256 {digest[:12]}...  ({label})")
    return True


def fetch(url: str, destination: Path, attempts: int = 4, timeout: int = 60) -> None:
    """Download with a read timeout, retries and simple progress; raise OSError if all attempts fail."""
    last_error: OSError | None = None
    for attempt in range(1, attempts+1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, destination.open("wb") as handle:  # noqa: S310
                total = int(response.headers.get("Content-Length") or 0)
                done, shown = 0, -1
                while chunk := response.read(1 << 16):
                    handle.write(chunk)
                    done += len(chunk)
                    if total and (percent := done*100//total) // 10 != shown:
                        shown = percent // 10
                        print(f"    {percent:3d}%  ({done/1e6:.1f} of {total/1e6:.1f} MB)", flush=True)
            if total and done != total:
                raise OSError(f"incomplete download ({done} of {total} bytes)")
            return
        except OSError as error:  # URLError, timeouts and connection resets are all OSError
            last_error = error
            if attempt < attempts:
                print(f"    Attempt {attempt} failed ({error}); retrying...", flush=True)
    raise last_error if last_error else OSError("download failed")


def download_weights(url: str) -> None:
    """Download to a temporary file; keep it only if complete (and, for the release, hash-checked)."""
    temporary = WEIGHTS.with_suffix(".download")
    print(f"    Downloading detector weights from {url}")
    try:
        fetch(url, temporary)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        print(f"    WARNING: download failed ({error}).")
        return
    if url == RELEASE_WEIGHTS_URL and sha256(temporary) != RELEASE_WEIGHTS_SHA256:
        temporary.unlink(missing_ok=True)
        print("    WARNING: the downloaded file does not match the published SHA-256; it was deleted.")
        return
    temporary.replace(WEIGHTS)


def fetch_pose_model() -> None:
    target = ROOT / POSE_WEIGHTS
    if target.exists():
        print(f"    {POSE_WEIGHTS} already present.")
        return
    from ultralytics import YOLO

    YOLO(POSE_WEIGHTS)  # Ultralytics downloads it into the current folder (the project root)
    print(f"    Downloaded {POSE_WEIGHTS}.")


def smoke_test() -> None:
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    names = sorted(model.names.values()) if isinstance(model.names, dict) else model.names
    model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)
    print(f"    Detector loaded and ran on a test frame. Classes: {', '.join(names)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="path to a trained best.pt to copy into models/")
    parser.add_argument("--weights-url", default=os.environ.get("PPE_WEIGHTS_URL", RELEASE_WEIGHTS_URL),
                        help="where to download best.pt if models/best.pt is missing "
                             "(default: the project's GitHub Release; env PPE_WEIGHTS_URL)")
    parser.add_argument("--no-download", action="store_true",
                        help="never download weights (offline install; use --weights or copy models/best.pt)")
    parser.add_argument("--torch", choices=["auto", "cpu", "gpu"], default="auto",
                        help="PyTorch build: auto (default) picks CPU unless an NVIDIA GPU is found")
    parser.add_argument("--extras", default="ui",
                        help="comma-separated optional extras from pyproject.toml (default: ui)")
    parser.add_argument("--skip-pose", action="store_true", help="do not download the pose model now")
    parser.add_argument("--test", action="store_true", help="run the unit tests at the end")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        sys.exit(f"ERROR: Python 3.10 or newer is required (found {platform.python_version()}).")
    print(f"PPE compliance setup  |  {platform.system()} {platform.machine()}  |  Python {platform.python_version()}")
    os.chdir(ROOT)

    say("Step 1/6  Upgrading pip")
    pip("install", "--upgrade", "pip")
    say("Step 2/6  Installing PyTorch")
    install_torch(args.torch)
    say("Step 3/6  Installing the project")
    extras = ",".join(part.strip() for part in args.extras.split(",") if part.strip())
    pip("install", "-e", f".[{extras}]" if extras else ".")
    say("Step 4/6  Detector weights")
    have_weights = place_weights(args.weights, None if args.no_download else args.weights_url)
    say("Step 5/6  Pose model")
    if args.skip_pose:
        print("    Skipped (--skip-pose). It downloads automatically on first use.")
    else:
        try:
            fetch_pose_model()
        except Exception as error:  # network problems should not abort the whole setup
            print(f"    WARNING: could not download {POSE_WEIGHTS} now ({error}).\n"
                  "    It will be retried automatically the first time you use automatic visibility.")
    say("Step 6/6  Smoke test")
    if have_weights:
        smoke_test()
    else:
        print("    Skipped: no models/best.pt yet.")
    if args.test:
        say("Running the unit tests")
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], check=True, cwd=ROOT)

    windows = platform.system() == "Windows"
    run_app = r".\run-app.bat" if windows else "./run-app.sh"
    ppe = r".\.venv\Scripts\ppe.exe" if windows else ".venv/bin/ppe"
    print("\nSetup finished." + ("" if have_weights else "  (Add models/best.pt before using the app.)"))
    print(f"  Start the web app:   {run_app}")
    print(f"  Phones on the same Wi-Fi:  {run_app} --lan")
    print(f"  Command line help:   {ppe} --help")
    print("  User guide:          docs/guides/user-guide.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
