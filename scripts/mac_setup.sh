#!/usr/bin/env bash
set -euo pipefail

echo "=== AETHER-3D Apple Silicon Setup ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  echo "Detected Apple Silicon (arm64). Installing PyTorch (MPS) + Apple MLX..."
  pip install -e ".[mac,dev]"
else
  echo "Detected $(uname -s)/$(uname -m). Installing standard PyTorch..."
  pip install -e ".[dev]"
fi

echo "Verifying installation..."
aether3d info
echo "Setup complete! Run: aether3d benchmark --quant int4"
