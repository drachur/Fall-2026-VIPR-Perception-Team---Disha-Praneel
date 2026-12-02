#!/usr/bin/env bash
# Load the PYNQ DPU (pynq-dpu 2.5, /usr/lib/dpu.xclbin) the safe way. Run ON THE BOARD as root:
#   sudo bash ~/kr260-lidar-accel/board/load_dpu_overlay.sh
#
# Why: dfx-mgr loads the k26-starter-kits base design at every boot. That design has no DPU, and
# letting VART/XRT load dpu.xclbin underneath the live base design hard-locked the board on
# 2026-11-06. Unload the dfx-mgr app first, then let PYNQ program the PL and register the xclbin.
# Afterwards any user in the 'render' group can run VART on the DPU. Repeat after every reboot.
set -euo pipefail
echo "== before"; cat /sys/class/fpga_manager/fpga0/state; xmutil listapps 2>&1 | tail -n +1 | head -8
echo "== xmutil unloadapp"; xmutil unloadapp || true
set +u; source /etc/profile.d/pynq_venv.sh; set -u
cd /usr/local/share/pynq-venv/lib/python3.10/site-packages/pynq_dpu
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit'); print('DPU overlay loaded')"
echo "== after"; xbutil examine -d 0000:00:00.0 -r dynamic-regions 2>&1 | sed -n 1,20p
