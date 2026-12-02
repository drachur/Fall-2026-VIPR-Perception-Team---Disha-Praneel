#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=45
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_imu_pipeline"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup()
{
    echo
    echo "Stopping Step 4 IMU test processes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM


echo "=============================================="
echo " STEP 4 - DRIFTMIER -> AUTOWARE IMU TEST"
echo "=============================================="


# ----------------------------------------------------------
# 1. Replay Driftmier OXTS IMU into Autoware raw IMU topic
# ----------------------------------------------------------

echo "[1/2] Starting Aug. 5 OXTS IMU replay..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics /oxts/imu \
--remap /oxts/imu:=/sensing/imu/tamagawa/imu_raw \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# 2. Start Autoware sensing stack
# ----------------------------------------------------------

echo "[2/2] Starting Autoware sensing..."

ros2 launch autoware_launch autoware.launch.xml \
map_path:="$HOME/driftmier_feasibility/autoware_map_aug05" \
vehicle_model:=sample_vehicle \
sensor_model:=carla_sensor_kit \
launch_vehicle:=false \
launch_system:=false \
launch_map:=false \
launch_localization:=false \
launch_perception:=false \
launch_planning:=false \
launch_control:=false \
launch_api:=false \
launch_sensing:=true \
launch_sensing_driver:=true \
use_sim_time:=true \
>"$LOG_DIR/autoware_sensing.log" 2>&1 &

PIDS+=($!)

sleep 10


# ----------------------------------------------------------
# Verify raw + corrected IMU directly
# ----------------------------------------------------------

python3 - <<'PY'
import time

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Imu


rclpy.init()

node = Node("step4_imu_verifier")

qos = QoSProfile(depth=10)

raw_count = 0
corrected_count = 0

raw_first = None
corrected_first = None


def raw_cb(msg):
    global raw_count, raw_first

    raw_count += 1

    if raw_first is None:
        raw_first = msg


def corrected_cb(msg):
    global corrected_count, corrected_first

    corrected_count += 1

    if corrected_first is None:
        corrected_first = msg


node.create_subscription(
    Imu,
    "/sensing/imu/tamagawa/imu_raw",
    raw_cb,
    qos,
)

node.create_subscription(
    Imu,
    "/sensing/imu/imu_data",
    corrected_cb,
    qos,
)


start = time.monotonic()

while time.monotonic() - start < 5.0:
    rclpy.spin_once(node, timeout_sec=0.05)


print()
print("========== RESULTS ==========")

print("Raw OXTS IMU messages received:      ", raw_count)
print("Autoware corrected IMU received:     ", corrected_count)


if raw_first is not None:

    print()
    print("RAW INPUT:")
    print("  frame_id:", raw_first.header.frame_id)

    print(
        "  angular_velocity:",
        raw_first.angular_velocity.x,
        raw_first.angular_velocity.y,
        raw_first.angular_velocity.z,
    )

    print(
        "  linear_acceleration:",
        raw_first.linear_acceleration.x,
        raw_first.linear_acceleration.y,
        raw_first.linear_acceleration.z,
    )


if corrected_first is not None:

    print()
    print("AUTOWARE OUTPUT:")
    print("  frame_id:", corrected_first.header.frame_id)

    print(
        "  angular_velocity:",
        corrected_first.angular_velocity.x,
        corrected_first.angular_velocity.y,
        corrected_first.angular_velocity.z,
    )

    print(
        "  linear_acceleration:",
        corrected_first.linear_acceleration.x,
        corrected_first.linear_acceleration.y,
        corrected_first.linear_acceleration.z,
    )


print()

if raw_count == 0:

    print("RESULT: FAIL - Autoware raw IMU topic did not receive the bag.")

elif corrected_count == 0:

    print(
        "RESULT: PARTIAL PASS - Driftmier IMU reached Autoware, "
        "but imu_corrector produced no output."
    )

else:

    print(
        "RESULT: PASS - Driftmier OXTS IMU passed through "
        "Autoware imu_corrector."
    )


node.destroy_node()
rclpy.shutdown()

PY


echo
echo "=============================================="
echo " RELEVANT AUTOWARE IMU LOGS"
echo "=============================================="

grep -Ei \
'imu|corrector|error|fatal|exception' \
"$LOG_DIR/autoware_sensing.log" \
| tail -40 || true


echo
echo "Logs saved in:"
echo "$LOG_DIR"

