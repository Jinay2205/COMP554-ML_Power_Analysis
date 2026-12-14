#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Use an Apple Silicon Mac and a native arm64 Terminal/Python."
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -c 'import torch, torchvision, matplotlib' 2>/dev/null || {
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
}
unset PYTORCH_ENABLE_MPS_FALLBACK
experiment_script=run_experiment.py
if [[ "${1:-}" == "--energy" ]]; then
  experiment_script=run_energy_blocks.py
  shift
fi
echo "Confirming MPS GPU availability..."
.venv/bin/python -c 'import platform, torch; print("Python:", platform.machine(), "PyTorch:", torch.__version__, "MPS:", torch.backends.mps.is_available()); assert torch.backends.mps.is_available(), "MPS is unavailable"'
echo "macOS needs your password for powermetrics only. Password typing is invisible."
sudo -v
# Python itself stays under your user account. Prevent sleep during the sweep.
/usr/bin/caffeinate -i .venv/bin/python -u "$experiment_script" "$@"
