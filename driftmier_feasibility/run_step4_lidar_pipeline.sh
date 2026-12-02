#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=44
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_lidar_pipeline"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup()
{
    echo
    echo "Stopping Step 4 test processes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM


echo "=============================================="
echo " STEP 4 - DRIFTMIER -> AUTOWARE LIDAR TEST"
echo "=============================================="
echo


# ----------------------------------------------------------
# 1. Replay real Driftmier LiDAR + TF
# ----------------------------------------------------------

echo "[1/4] Starting Aug. 5 Driftmier bag..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics \
/lidar/points \
/tf \
/tf_static \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# 2. Convert Ouster PointCloud2 -> Autoware PointXYZIRC
# ----------------------------------------------------------

echo "[2/4] Starting Ouster -> PointXYZIRC adapter..."

python3 \
"$HOME/driftmier_feasibility/configs/ouster_to_xyzirc.py" \
>"$LOG_DIR/adapter.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# 3. Temporary feasibility frame bridge
# ----------------------------------------------------------

echo "[3/4] Starting temporary base_link -> base_footprint bridge..."

ros2 run tf2_ros static_transform_publisher \
--x 0 \
--y 0 \
--z 0 \
--roll 0 \
--pitch 0 \
--yaw 0 \
--frame-id base_link \
--child-frame-id base_footprint \
>"$LOG_DIR/tf_bridge.log" 2>&1 &

PIDS+=($!)

sleep 1


# ----------------------------------------------------------
# 4. Start only the Autoware sensing stack
# ----------------------------------------------------------

echo "[4/4] Starting Autoware sensing..."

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

sleep 12


# ----------------------------------------------------------
# Direct ROS verification using BEST_EFFORT QoS
# ----------------------------------------------------------

echo
echo "=============================================="
echo " VERIFYING POINT CLOUD PIPELINE"
echo "=============================================="

python3 - <<'PY'
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)

from sensor_msgs.msg import PointCloud2


rclpy.init()

node = Node("step4_lidar_verifier")

qos = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)

raw_count = 0
processed_count = 0

raw_first = None
processed_first = None


def raw_cb(msg):
    global raw_count, raw_first

    raw_count += 1

    if raw_first is None:
        raw_first = msg


def processed_cb(msg):
    global processed_count, processed_first

    processed_count += 1

    if processed_first is None:
        processed_first = msg


node.create_subscription(
    PointCloud2,
    "/sensing/lidar/top/pointcloud_before_sync",
    raw_cb,
    qos,
)

node.create_subscription(
    PointCloud2,
    "/sensing/lidar/concatenated/pointcloud",
    processed_cb,
    qos,
)


start = time.monotonic()

while time.monotonic() - start < 8.0:
    rclpy.spin_once(node, timeout_sec=0.1)


print()
print("========== RESULTS ==========")

print(f"Raw adapted clouds received:       {raw_count}")
print(f"Processed Autoware clouds received: {processed_count}")


if raw_first is not None:

    print()
    print("RAW ADAPTER OUTPUT:")

    print("  frame_id:", raw_first.header.frame_id)
    print("  point_step:", raw_first.point_step)

    print(
        "  fields:",
        [
            (
                f.name,
                f.offset,
                f.datatype,
            )
            for f in raw_first.fields
        ],
    )


if processed_first is not None:

    print()
    print("AUTOWARE PROCESSED OUTPUT:")

    print(
        "  frame_id:",
        processed_first.header.frame_id,
    )

    print(
        "  point_step:",
        processed_first.point_step,
    )

    print(
        "  width:",
        processed_first.width,
    )

    print(
        "  height:",
        processed_first.height,
    )


print()
if raw_count == 0:

    print("RESULT: FAIL - adapter output was not received.")

elif processed_count == 0:

    print(
        "RESULT: PARTIAL PASS - PointXYZIRC adapter works, "
        "but Autoware preprocessing still rejected/stopped the cloud."
    )

else:

    print(
        "RESULT: PASS - Driftmier Ouster LiDAR successfully passed "
        "through the adapter and Autoware preprocessing."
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
echo " RELEVANT AUTOWARE MESSAGES"
echo "=============================================="

grep -Ei \
'pointcloud layout|crop_box_filter_self|aborting|error|fatal' \
"$LOG_DIR/autoware_sensing.log" \
| tail -40 || true


echo
echo "Logs saved in:"
echo "$LOG_DIR"

