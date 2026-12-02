#!/usr/bin/env bash
# Run a command inside the pinned Vitis AI 3.5 container, project mounted at /work, no network.
#
#   tools/vai.sh tf <cmd...>   TransFuser env: timm 0.6.7 (TransFuser's pin, local wheel)
#   tools/vai.sh if <cmd...>   InterFuser env: InterFuser's vendored timm 0.4.13 on PYTHONPATH
#
# e.g. tools/vai.sh if python tools/dump_reference.py --model interfuser --synthetic 4
#      VAI_DATA=/some/dir tools/vai.sh tf python ...   (mounts /some/dir read-only at /data)
set -euo pipefail
IMG=xilinx/vitis-ai-pytorch-cpu@sha256:baf43fd9d6e1ea5a2c12b727ac3aafd15ead936172bcd636d7af98b0cca49298
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV=${1:?usage: tools/vai.sh tf|if <cmd...>}; shift
case "$ENV" in
  tf) SETUP="pip install -q --no-deps --no-index tools/wheels/timm-0.6.7-py3-none-any.whl" ;;
  if) SETUP="export PYTHONPATH=/work/third_party/interfuser/interfuser\${PYTHONPATH:+:\$PYTHONPATH}" ;;
  *) echo "first argument must be tf or if" >&2; exit 2 ;;
esac
CMD=$(printf '%q ' "$@")
# Optional read-only data mount: VAI_DATA=/path/to/dir -> /data inside the container
EXTRA=()
if [ -n "${VAI_DATA:-}" ]; then EXTRA=(-v "$(cd "$VAI_DATA" && pwd)":/data:ro); fi
docker run --rm --network none -v "$ROOT":/work "${EXTRA[@]}" -w /work -e HOME=/tmp "$IMG" bash -lc "
  source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch &&
  $SETUP && rc=0 && { $CMD || rc=\$?; };
  chown -R --from=0:0 $(id -u):$(id -g) /work; exit \$rc"
