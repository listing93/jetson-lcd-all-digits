#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-$HOME/jetson-lcd-all-digits}"
VENV_DIR="$PROJECT_DIR/.venv-ctc-jetson"
WHEEL_NAME="torch-1.10.0-cp36-cp36m-linux_aarch64.whl"
WHEEL_URL="https://nvidia.box.com/shared/static/fjtbno0vpo676a25cgvuqc1wty0fkkg6.whl"

echo "[1/7] Installing system packages"
sudo apt-get update
sudo apt-get install -y \
  python3-pip \
  python3-venv \
  libopenblas-base \
  libopenmpi-dev \
  libomp-dev \
  libjpeg-dev \
  zlib1g-dev

echo "[2/7] Creating Python 3.6 virtual environment"
cd "$PROJECT_DIR"
python3 -m venv --system-site-packages "$VENV_DIR"

echo "[3/7] Activating environment"
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

echo "[4/7] Installing Python 3.6-compatible packaging tools"
python3 -m pip install --upgrade \
  "pip<22" \
  "setuptools<60" \
  wheel

echo "[5/7] Installing NumPy/Cython"
python3 -m pip install \
  "Cython<3" \
  "numpy==1.19.4"

echo "[6/7] Downloading JetPack 4 / Python 3.6 PyTorch wheel"
if [ ! -f "$PROJECT_DIR/$WHEEL_NAME" ]; then
  wget "$WHEEL_URL" \
    -O "$PROJECT_DIR/$WHEEL_NAME"
fi

echo "[7/7] Installing PyTorch"
python3 -m pip install \
  "$PROJECT_DIR/$WHEEL_NAME"

echo
echo "Installation complete."
echo "Activate with:"
echo "source $VENV_DIR/bin/activate"
echo
echo "Verify with:"
echo "python3 tools/check_jetson_pytorch.py"
