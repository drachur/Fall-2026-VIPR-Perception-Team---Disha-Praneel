#!/usr/bin/env bash
# Run ON the Jetson. Captures everything needed for Checklist step 1 + deliverable 7.
#   bash jetson_inventory.sh | tee inventory_$(date +%Y%m%d).txt
set -u

hr(){ printf '\n===== %s =====\n' "$1"; }

hr "DATE / HOST"
date -Is; hostname; hostname -I

hr "CARRIER / MODULE"
tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
cat /etc/nv_tegra_release 2>/dev/null
cat /etc/nv_boot_control.conf 2>/dev/null | grep -i -E 'TNSPEC|COMPATIBLE'

hr "L4T / JETPACK"
dpkg -l 2>/dev/null | grep -E 'nvidia-l4t-core|nvidia-jetpack' || echo "(nvidia-jetpack meta-package not installed; use L4T above)"
apt-cache policy nvidia-jetpack 2>/dev/null | head -3

hr "OS / KERNEL / ARCH"
lsb_release -a 2>/dev/null; uname -a

hr "CUDA / cuDNN / TensorRT"
(nvcc --version 2>/dev/null || cat /usr/local/cuda/version.json 2>/dev/null) | head -20
dpkg -l 2>/dev/null | grep -E 'cudnn|tensorrt|libnvinfer' | awk '{print $2, $3}'

hr "ZED SDK"
grep -i -E 'VERSION' /usr/local/zed/zed-config-version.cmake 2>/dev/null || echo "(ZED SDK not found at /usr/local/zed)"
ls /usr/local/zed/tools 2>/dev/null

hr "ZED PYTHON API"
python3 -c "import pyzed.sl as sl; print('pyzed OK, SDK', sl.Camera.get_sdk_version())" 2>&1 | tail -2

hr "CAMERA ON THE BUS  <-- model decides the architecture path"
lsusb 2>/dev/null | grep -i -E 'stereolabs|2b03' || echo "(no USB ZED seen)"
ls /dev/video* 2>/dev/null
# ZED X / X One are GMSL, not USB:
dmesg 2>/dev/null | grep -i -E 'zed|max9296|gmsl' | tail -10

hr "CAMERA IDENTITY VIA SDK"
python3 - <<'PY' 2>&1 | tail -20
try:
    import pyzed.sl as sl
    for d in sl.Camera.get_device_list():
        print("MODEL:", d.camera_model, "| SERIAL:", d.serial_number,
              "| STATE:", d.camera_state, "| PATH:", d.path)
except Exception as e:
    print("pyzed unavailable:", e)
PY

hr "ZED X DRIVER / DAEMON  <-- GMSL2 cameras are invisible without this"
systemctl status zed_x_daemon --no-pager 2>&1 | head -5
dpkg -l 2>/dev/null | grep -i -E 'zed-x|zedx|stereolabs' | awk '{print $2, $3}'
ls /usr/local/zed/tools/ZED_Explorer >/dev/null 2>&1 && echo "ZED tools present"

hr "GMSL LINK STATE"
dmesg 2>/dev/null | grep -i -E 'max9296|max96712|gmsl|deserializer|tegra-capture' | tail -15

hr "CAMERA CONFIG DETAIL (lens variant / FW / baseline)"
python3 - <<'PY2' 2>&1 | tail -30
try:
    import pyzed.sl as sl
    cam = sl.Camera()
    ip = sl.InitParameters()
    ip.coordinate_units = sl.UNIT.METER
    ip.camera_image_flip = sl.FLIP_MODE.OFF   # OFF here on purpose: see raw orientation
    if cam.open(ip) != sl.ERROR_CODE.SUCCESS:
        print("open() failed -- is zed_x_daemon running?")
    else:
        i = cam.get_camera_information()
        c = i.camera_configuration
        print("MODEL      :", i.camera_model)
        print("SERIAL     :", i.serial_number)
        print("FIRMWARE   :", c.firmware_version)
        print("RESOLUTION :", c.resolution.width, "x", c.resolution.height)
        print("FPS        :", c.fps)
        cp = c.calibration_parameters
        print("BASELINE_m :", cp.get_camera_baseline())
        print("LEFT fx,fy :", cp.left_cam.fx, cp.left_cam.fy)
        print("LEFT cx,cy :", cp.left_cam.cx, cp.left_cam.cy)
        print("SENSORS    :", i.sensors_configuration.is_sensor_available(sl.SENSOR_TYPE.ACCELEROMETER))
        cam.close()
except Exception as e:
    print("pyzed query failed:", e)
PY2

hr "POWER / THERMAL / PERF MODE"
nvpmodel -q 2>/dev/null
cat /sys/devices/virtual/thermal/thermal_zone*/type 2>/dev/null | paste -sd' '
cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | paste -sd' '
free -h; df -h / | tail -1

hr "DONE"
