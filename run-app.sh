#!/usr/bin/env bash
# Start the PPE compliance web app.
#   ./run-app.sh          # this computer only: http://127.0.0.1:8501
#   ./run-app.sh --lan    # also reachable by phones/tablets on the same Wi-Fi
#   PPE_PORT=8502 ./run-app.sh   # use another port if 8501 is busy
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Not installed yet. Run: bash install.sh"; exit 1
fi
ADDRESS=127.0.0.1
PORT="${PPE_PORT:-8501}"
if [ "${1:-}" = "--lan" ]; then
  ADDRESS=0.0.0.0
  IP=$( (hostname -I 2>/dev/null || ipconfig getifaddr en0 2>/dev/null || true) | awk '{print $1}')
  echo "Phones/tablets on the same Wi-Fi can open: http://${IP:-<this-computer-ip>}:${PORT}"
  shift
fi
exec .venv/bin/python -m streamlit run app/streamlit_app.py \
  --server.address "$ADDRESS" --server.port "$PORT" --browser.gatherUsageStats false "$@"
