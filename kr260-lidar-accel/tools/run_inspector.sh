#!/usr/bin/env bash
# Runs the Vitis AI 3.5 inspector in the pinned container. Args are passed to inspect_lidar_branches.py.
set -euo pipefail
IMG=xilinx/vitis-ai-pytorch-cpu@sha256:baf43fd9d6e1ea5a2c12b727ac3aafd15ead936172bcd636d7af98b0cca49298
ROOT=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm -v "$ROOT":/work -w /work -e HOME=/tmp "$IMG" bash -lc "
  source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch &&
  pip install -q --no-deps --no-index tools/wheels/timm-0.6.7-py3-none-any.whl &&
  python tools/inspect_lidar_branches.py $* ;
  chown -R $(id -u):$(id -g) /work/reports"
