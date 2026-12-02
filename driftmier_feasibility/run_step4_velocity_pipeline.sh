#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=47
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_velocity_pipeline"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup()
{
    echo
    echo "Stopping Step 4 velocity test processes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM


echo "=============================================="
echo " STEP 4 - DRIFTMIER -> AUTOWARE VELOCITY TEST"
echo "=============================================="


echo "[1/3] Starting Aug. 5 OXTS velocity replay..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics /oxts/velocity \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2


echo "[2/3] Starting TwistStamped -> VelocityReport adapter..."

python3 \
"$HOME/driftmier_feasibility/configs/oxts_velocity_to_report.py" \
>"$LOG_DIR/adapter.log" 2>&1 &

PIDS+=($!)

sleep 2


echo "[3/3] Starting Autoware vehicle velocity converter..."

ros2 launch autoware_vehicle_velocity_converter \
vehicle_velocity_converter.launch.xml \
input_vehicle_velocity_topic:=/vehicle/status/velocity_status \
output_twist_with_covariance:=/sensing/vehicle_velocity_converter/twist_with_covariance \
>"$LOG_DIR/converter.log" 2>&1 &

PIDS+=($!)

sleep 5


python3 - <<'PY'
import time
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile

from geometry_msgs.msg import TwistStamped
from geometry_msgs.msg import TwistWithCovarianceStamped
from autoware_vehicle_msgs.msg import VelocityReport


rclpy.init()

node = Node("step4_velocity_verifier")

qos = QoSProfile(depth=10)

raw_count = 0
report_count = 0
converted_count = 0

raw_first = None
report_first = None
converted_first = None


def raw_cb(msg):
    global raw_count, raw_first

    raw_count += 1

    if raw_first is None:
        raw_first = msg


def report_cb(msg):
    global report_count, report_first

    report_count += 1

    if report_first is None:
        report_first = msg


def converted_cb(msg):
    global converted_count, converted_first

    converted_count += 1

    if converted_first is None:
        converted_first = msg


node.create_subscription(
    TwistStamped,
    '/oxts/velocity',
    raw_cb,
    qos
)

node.create_subscription(
    VelocityReport,
    '/vehicle/status/velocity_status',
    report_cb,
    qos
)

node.create_subscription(
    TwistWithCovarianceStamped,
    '/sensing/vehicle_velocity_converter/twist_with_covariance',
    converted_cb,
    qos
)


start = time.monotonic()

while time.monotonic() - start < 5.0:
    rclpy.spin_once(node, timeout_sec=0.05)


print()
print("========== RESULTS ==========")

print("Raw OXTS velocity messages:          ", raw_count)
print("Autoware VelocityReport messages:    ", report_count)
print("Converted twist messages:            ", converted_count)


if raw_first is not None:
    print()
    print("RAW OXTS:")
    print("  frame_id:", raw_first.header.frame_id)
    print("  linear x:", raw_first.twist.linear.x)
    print("  linear y:", raw_first.twist.linear.y)
    print("  angular z:", raw_first.twist.angular.z)


if report_first is not None:
    print()
    print("VELOCITY REPORT:")
    print("  frame_id:", report_first.header.frame_id)
    print(
        "  longitudinal_velocity:",
        report_first.longitudinal_velocity
    )
    print(
        "  lateral_velocity:",
        report_first.lateral_velocity
    )
    print(
        "  heading_rate:",
        report_first.heading_rate
    )


if converted_first is not None:
    print()
    print("AUTOWARE TWIST OUTPUT:")
    print("  frame_id:", converted_first.header.frame_id)
    print(
        "  linear x:",
        converted_first.twist.twist.linear.x
    )
    print(
        "  linear y:",
        converted_first.twist.twist.linear.y
    )
    print(
        "  angular z:",
        converted_first.twist.twist.angular.z
    )


print()

if raw_count == 0:
    print("RESULT: FAIL - OXTS velocity not received.")

elif report_count == 0:
    print(
        "RESULT: PARTIAL PASS - raw velocity received, "
        "but VelocityReport adapter produced no output."
    )

elif converted_count == 0:
    print(
        "RESULT: PARTIAL PASS - VelocityReport works, "
        "but Autoware velocity converter produced no output."
    )

else:
    print(
        "RESULT: PASS - Driftmier OXTS velocity successfully "
        "passed through the Autoware velocity pipeline."
    )


node.destroy_node()
rclpy.shutdown()

PY


echo
echo "=============================================="
echo " ADAPTER LOG"
echo "=============================================="

tail -10 "$LOG_DIR/adapter.log" || true


echo
echo "=============================================="
echo " CONVERTER LOG"
echo "=============================================="

tail -30 "$LOG_DIR/converter.log" || true


echo
echo "Logs saved in:"
echo "$LOG_DIR"

