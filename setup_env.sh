#!/usr/bin/env bash
# Set up the Python virtual environment and install all StegaCL dependencies (Linux/macOS).
set -euo pipefail

CUDA_VERSION="cu124"
DOWNLOAD_DATA=0
DATA_ROOT="./data"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) CUDA_VERSION="$2"; shift 2 ;;
    --download-data) DOWNLOAD_DATA=1; shift ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./setup_env.sh [--cuda cu124|cu121|cpu] [--download-data] [--data-root DIR]"
      exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo "=== StegaCL Environment Setup (Linux/macOS) ==="

if [[ ! -d ".venv" ]]; then
  echo "[1/4] Creating virtual environment at ./.venv ..."
  python3 -m venv .venv
else
  echo "[1/4] Using existing virtual environment at ./.venv"
fi

VENV_PY="$REPO_ROOT/.venv/bin/python"
VENV_PIP="$REPO_ROOT/.venv/bin/pip"

echo "[2/4] Upgrading pip ..."
"$VENV_PY" -m pip install --upgrade pip

echo "[3/4] Installing PyTorch ($CUDA_VERSION) and requirements.txt ..."
if [[ "$CUDA_VERSION" == "cpu" ]]; then
  "$VENV_PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  "$VENV_PIP" install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"
fi
"$VENV_PIP" install -r requirements.txt

echo "[4/4] Verifying environment ..."
"$VENV_PY" -c "import torch, torchvision, numpy, scipy, sklearn, skimage, pandas, yaml, PIL, matplotlib; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

if [[ "$DOWNLOAD_DATA" -eq 1 ]]; then
  echo "[Data] Downloading and verifying CIFAR-10 & GTSRB into $DATA_ROOT ..."
  "$VENV_PY" scripts/stage0_prepare_data.py --dataset all --data-root "$DATA_ROOT" --download
fi

echo ""
echo "Setup complete! Run ./run_pipeline.sh for the interactive stage menu."

