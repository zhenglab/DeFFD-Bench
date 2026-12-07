#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pff_dir="$(cd -- "$bundle_dir/.." && pwd)"
if [ "$(uname -m)" != "x86_64" ]; then
  echo 'This bundle requires a Linux x86_64 server.' >&2
  exit 1
fi
cd -- "$bundle_dir"
wheel="$bundle_dir/opencv_python_headless-4.10.0.84-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
if [ ! -f "$wheel" ]; then
  echo "Missing offline wheel: $wheel. Restore it from the original bundle before using this installer." >&2
  exit 1
fi
sha256sum --check SHA256SUMS
mkdir -p "$pff_dir/resource/yunet_runtime" "$pff_dir/resource/landmark_models"
python -m pip install --no-index --no-deps --disable-pip-version-check --upgrade \
  --target "$pff_dir/resource/yunet_runtime" \
  "$bundle_dir/opencv_python_headless-4.10.0.84-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
cp -- "$bundle_dir/face_detection_yunet_2023mar.onnx" "$pff_dir/resource/landmark_models/face_detection_yunet_2023mar.onnx"
python - "$pff_dir/resource/yunet_runtime" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import cv2
print('OpenCV:', cv2.__version__)
print('Loaded from:', cv2.__file__)
assert hasattr(cv2, 'FaceDetectorYN'), 'FaceDetectorYN unavailable'
PY
echo 'Offline installation complete. Return to the PFF directory to run the retry script.'
