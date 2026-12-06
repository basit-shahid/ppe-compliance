#!/usr/bin/env bash
# PPE compliance - one-command setup for Linux, macOS and Raspberry Pi (64-bit).
#   bash install.sh                         # set up everything
#   bash install.sh --weights ~/best.pt     # also copy the trained detector into models/
#   bash install.sh --help                  # all options
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=""
for candidate in "${PYTHON_BIN:-}" python3.12 python3.11 python3.10 python3.13 python3 python; do
  [ -n "$candidate" ] || continue
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PYTHON="$candidate"; break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "ERROR: Python 3.10 or newer was not found."
  echo "  Ubuntu/Debian/Raspberry Pi OS: sudo apt install python3 python3-venv python3-pip"
  echo "  macOS: install from https://www.python.org/downloads/ or 'brew install python@3.12'"
  exit 1
fi
echo "Using $($PYTHON --version) at $(command -v "$PYTHON")"

if [ ! -x .venv/bin/python ]; then
  echo "Creating virtual environment in .venv ..."
  if ! "$PYTHON" -m venv .venv; then
    echo "ERROR: could not create .venv. On Ubuntu/Debian run: sudo apt install python3-venv"
    exit 1
  fi
fi

# OpenCV needs a few system libraries on minimal Linux installs; warn instead of failing.
if [ "$(uname -s)" = "Linux" ] && command -v ldconfig >/dev/null 2>&1 && ! ldconfig -p | grep -q libGL.so.1; then
  echo "NOTE: libGL not found. If OpenCV fails to import, run: sudo apt install libgl1 libglib2.0-0"
fi

exec .venv/bin/python scripts/bootstrap.py "$@"
