#!/usr/bin/env bash
# Read-only inventory of a KR260 for manifest/run_manifest.yaml. Run ON THE BOARD.
# Changes nothing: no package installs, no overlay loads. xmutil queries need sudo.
set -u
sec() { printf '\n===== %s\n' "$1"; }
run() { printf '$ %s\n' "$*"; "$@" 2>&1 | head -n "${LINES_MAX:-60}"; }

sec os;        run cat /etc/os-release; run uname -a; run cat /proc/cmdline
sec hardware;  run cat /proc/device-tree/model; echo; run nproc; run free -h; run df -h /
sec network;   run ip -br addr
sec xmutil;    run sudo -n xmutil boardid; run sudo -n xmutil bootfw_status; run sudo -n xmutil listapps
sec firmware;  run ls -la /lib/firmware/xilinx
sec arch_json
find / -xdev \( -name 'arch.json' -o -name '*.xclbin' \) 2>/dev/null | while read -r f; do
  echo "$f  $(sha256sum "$f" | cut -c1-16)"; case "$f" in *arch.json) cat "$f"; echo;; esac
done
sec dpu;       run ls /dev/dri /dev/dpu* ; command -v xdputil >/dev/null && run xdputil query
sec packages;  run sh -c "dpkg -l | grep -iE 'vart|xir|vitis|xrt|zocl|dpu|kria' | awk '{print \$2, \$3}'"
run sh -c "snap list 2>/dev/null | grep -iE 'xlnx|kria'"
sec python;    run python3 -c "import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)"
python3 -c "import vart, xir; print('vart/xir python bindings OK')" 2>&1
sec power;     ls /sys/class/hwmon/*/name 2>/dev/null | while read -r n; do echo "$n: $(cat "$n")"; done
