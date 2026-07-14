#!/usr/bin/env bash
set -euo pipefail
sudo apt update
sudo apt install -y git python3 python3-pip python3-opencv python3-numpy v4l-utils
python3 - <<'PY'
import sys
import cv2
import numpy as np
print("Python:", sys.version)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
PY
