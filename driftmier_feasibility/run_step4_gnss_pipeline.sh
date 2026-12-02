#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=46
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_gnss_pipeline"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup()
{
    echo
    echo "Stopping Step 4 GNSS test processes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM


echo "=============================================="
echo " STEP 4 - DRIFTMIER -> AUTOWARE GNSS TEST"
echo "=============================================="


# ----------------------------------------------------------
# 1. Publish Driftmier MGRS projection
# ----------------------------------------------------------

echo "[1/3] Starting map projection loader..."

ros2 run autoware_map_projection_loader \
autoware_map_projection_loader_node \
--ros-args \
-p map_projector_info_path:="$HOME/driftmier_feasibility/autoware_map_aug05/map_projector_info.yaml" \
-p lanelet2_map_path:="$HOME/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm" \
-r '~/map_projector_info:=/map/map_projector_info' \
>"$LOG_DIR/map_projection.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# 2. Replay real OXTS NavSatFix
# ----------------------------------------------------------

echo "[2/3] Starting Aug. 5 GNSS replay..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics /oxts/fix \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# 3. Run Autoware gnss_poser
# ----------------------------------------------------------

echo "[3/3] Starting Autoware gnss_poser..."

ros2 run autoware_gnss_poser gnss_poser \
--ros-args \
-p base_frame:=base_link \
-p gnss_base_frame:=navsat_link \
-p map_frame:=map \
-p use_gnss_ins_orientation:=false \
-p gnss_pose_pub_method:=0 \
-p buff_epoch:=1 \
-r '/fix:=/oxts/fix' \
-r '/gnss_pose_cov:=/sensing/gnss/pose_with_covariance' \
>"$LOG_DIR/gnss_poser.log" 2>&1 &

PIDS+=($!)

sleep 5


# ----------------------------------------------------------
# Verify input and converted pose
# ----------------------------------------------------------

python3 - <<'PY'
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile

from sensor_msgs.msg import NavSatFix
from geometry_msgs.msg import PoseWithCovarianceStamped


rclpy.init()

node = Node("step4_gnss_verifier")
qos = QoSProfile(depth=10)

fix_count = 0
pose_count = 0

first_fix = None
first_pose = None


def fix_cb(msg):
    global fix_count, first_fix
    fix_count += 1

    if first_fix is None:
        first_fix = msg


def pose_cb(msg):
    global pose_count, first_pose
    pose_count += 1

    if first_pose is None:
        first_pose = msg


node.create_subscription(
    NavSatFix,
    "/oxts/fix",
    fix_cb,
    qos,
)

node.create_subscription(
    PoseWithCovarianceStamped,
    "/sensing/gnss/pose_with_covariance",
    pose_cb,
    qos,
)


start = time.monotonic()

while time.monotonic() - start < 5.0:
    rclpy.spin_once(node, timeout_sec=0.05)


print()
print("========== RESULTS ==========")

print("Raw NavSatFix messages received:      ", fix_count)
print("Autoware GNSS poses received:         ", pose_count)


if first_fix is not None:
    print()
    print("RAW GNSS:")
    print("  frame_id:", first_fix.header.frame_id)
    print("  latitude:", first_fix.latitude)
    print("  longitude:", first_fix.longitude)
    print("  altitude:", first_fix.altitude)
    print("  status:", first_fix.status.status)


if first_pose is not None:
    p = first_pose.pose.pose.position
    q = first_pose.pose.pose.orientation

    print()
    print("AUTOWARE MAP POSE:")
    print("  frame_id:", first_pose.header.frame_id)
    print("  x:", p.x)
    print("  y:", p.y)
    print("  z:", p.z)

    print(
        "  orientation:",
        q.x,
        q.y,
        q.z,
        q.w,
    )

    print(
        "  covariance xyz:",
        first_pose.pose.covariance[0],
        first_pose.pose.covariance[7],
        first_pose.pose.covariance[14],
    )

    finite = all(
        math.isfinite(v)
        for v in [
            p.x, p.y, p.z,
            q.x, q.y, q.z, q.w,
        ]
    )

    print("  finite pose:", finite)


print()

if fix_count == 0:
    print("RESULT: FAIL - GNSS bag data was not received.")

elif pose_count == 0:
    print(
        "RESULT: PARTIAL PASS - NavSatFix reached Autoware, "
        "but gnss_poser produced no map pose."
    )

else:
    print(
        "RESULT: PASS - Driftmier GNSS was converted into "
        "an Autoware map-frame PoseWithCovarianceStamped."
    )


node.destroy_node()
rclpy.shutdown()
PY


echo
echo "=============================================="
echo " GNSS POSER LOGS"
echo "=============================================="

tail -40 "$LOG_DIR/gnss_poser.log" || true

echo
echo "Logs saved in:"
echo "$LOG_DIR"

