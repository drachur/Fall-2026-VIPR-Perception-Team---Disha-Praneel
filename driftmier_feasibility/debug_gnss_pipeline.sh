#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=46
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_gnss_debug"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup()
{
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM

echo "[1] Starting map projector..."

ros2 run autoware_map_projection_loader \
autoware_map_projection_loader_node \
--ros-args \
-p map_projector_info_path:="$HOME/driftmier_feasibility/autoware_map_aug05/map_projector_info.yaml" \
-p lanelet2_map_path:="$HOME/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm" \
-r '~/map_projector_info:=/map/map_projector_info' \
>"$LOG_DIR/projector.log" 2>&1 &

PIDS+=($!)

sleep 2

echo "[2] Starting GNSS bag..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics /oxts/fix \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2

echo "[3] Starting gnss_poser..."

ros2 run autoware_gnss_poser gnss_poser \
--ros-args \
-p base_frame:=base_link \
-p gnss_base_frame:=navsat_link \
-p map_frame:=map \
-p use_gnss_ins_orientation:=false \
-p gnss_pose_pub_method:=0 \
-p buff_epoch:=1 \
-r '~/input/fix:=/oxts/fix' \
-r '~/output/gnss_pose_cov:=/sensing/gnss/pose_with_covariance' \
>"$LOG_DIR/gnss_poser.log" 2>&1 &

PIDS+=($!)

sleep 5

echo
echo "========== PROJECTOR =========="
ros2 topic info /map/map_projector_info -v || true

echo
echo "========== GNSS INPUT =========="
ros2 topic info /oxts/fix -v || true

echo
echo "========== GNSS POSER NODE =========="
ros2 node list | grep -i gnss || true
ros2 node info /gnss_poser || true

echo
echo "========== OUTPUT TOPICS =========="
ros2 topic list -t | grep -E 'gnss|pose_with_covariance' || true

echo
echo "========== PROJECTOR LOG =========="
cat "$LOG_DIR/projector.log"

echo
echo "========== GNSS POSER LOG =========="
cat "$LOG_DIR/gnss_poser.log"

