#!/usr/bin/env bash

source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=48
unset ROS_LOCALHOST_ONLY

LOG_DIR="$HOME/driftmier_feasibility/logs/step4_route"
mkdir -p "$LOG_DIR"

PIDS=()

# Clean stale mission-planner processes from previous feasibility runs.
pkill -9 -f mission_planner_container 2>/dev/null || true
pkill -9 -f driftmier_mission_planner.launch.xml 2>/dev/null || true
sleep 2

cleanup()
{
    echo
    echo "Stopping localization feasibility processes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM


echo "================================================"
echo " STEP 4 - DRIFTMIER LOCALIZATION FEASIBILITY"
echo "================================================"


# ----------------------------------------------------------
# MAP PROJECTION
# ----------------------------------------------------------

echo "[1/10] Map projection..."

ros2 run autoware_map_projection_loader \
autoware_map_projection_loader_node \
--ros-args \
-p map_projector_info_path:="$HOME/driftmier_feasibility/autoware_map_aug05/map_projector_info.yaml" \
-p lanelet2_map_path:="$HOME/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm" \
-r '~/map_projector_info:=/map/map_projector_info' \
>"$LOG_DIR/projector.log" 2>&1 &

PIDS+=($!)

sleep 1



# ----------------------------------------------------------
# VECTOR MAP
# ----------------------------------------------------------

echo "[MAP] Loading Driftmier Lanelet2 vector map..."

ros2 run autoware_map_loader \
autoware_lanelet2_map_loader \
--ros-args \
-p lanelet2_map_path:="$HOME/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm" \
-p allow_unsupported_version:=true \
-p center_line_resolution:=5.0 \
-p use_waypoints:=true \
-r '~/input/map_projector_info:=/map/map_projector_info' \
>"$LOG_DIR/vector_map.log" 2>&1 &

PIDS+=($!)

sleep 3


# ----------------------------------------------------------
# MISSION PLANNER
# ----------------------------------------------------------



sleep 3

# ----------------------------------------------------------
# BAG
# ----------------------------------------------------------

echo "[2/10] Replay OXTS GNSS + IMU + velocity..."

ros2 bag play \
"$HOME/driftmier_feasibility/bag_aug05/drive_20260805_150756" \
--loop \
--clock \
--topics \
/oxts/fix \
/oxts/imu \
/oxts/velocity \
--remap \
/oxts/imu:=/sensing/imu/tamagawa/imu_raw \
>"$LOG_DIR/bag.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# TEMPORARY IMU EXTRINSIC
# ----------------------------------------------------------


echo "[PLANNING] Waiting for Driftmier bag /clock..."

if timeout 10 ros2 topic echo --once /clock >/dev/null 2>&1; then
    echo "[PLANNING] /clock is active."
else
    echo "BLOCKER: bag /clock did not become active."
    exit 1
fi

echo "[PLANNING] Starting full rule-based planning stack..."

ros2 launch autoware_launch \
planning_simulator.launch.xml \
map_path:="$HOME/driftmier_feasibility/autoware_map_aug05" \
vehicle_model:=sample_vehicle \
sensor_model:=sample_sensor_kit \
planning_setting:=rule_based \
behavior_path_planner_type:=path_generator \
launch_map:=false \
launch_sensing:=false \
launch_sensing_driver:=false \
launch_localization:=false \
localization_sim_mode:=none \
launch_vehicle:=false \
vehicle_simulation:=false \
launch_control:=false \
launch_api:=false \
launch_perception:=true \
launch_planning:=true \
launch_system:=false \
rviz:=false \
is_simulation:=true \
use_sim_time:=true \
perception/enable_detection_failure:=false \
perception/enable_object_recognition:=true \
perception/enable_traffic_light:=false \
launch_static_obstacle_avoidance:=false \
launch_goal_planner_module:=false \
launch_start_planner_module:=false \
launch_sampling_planner_module:=false \
launch_lane_change_left_module:=false \
launch_lane_change_right_module:=false \
launch_external_request_lane_change_left_module:=false \
launch_external_request_lane_change_right_module:=false \
launch_dynamic_obstacle_avoidance:=false \
launch_avoidance_by_lane_change_module:=false \
launch_obstacle_stop_module:=false \
launch_obstacle_slow_down_module:=false \
launch_obstacle_cruise_module:=false \
launch_dynamic_obstacle_stop_module:=false \
launch_obstacle_velocity_limiter_module:=false \
launch_run_out_module:=false \
launch_road_user_stop_module:=false \
>"$LOG_DIR/planning_stack.log" 2>&1 &

PIDS+=($!)


echo "[PLANNING] Allowing planning nodes to initialize on bag time..."
sleep 5

echo "[PLANNING] Publishing feasibility-only autonomous operation mode..."

ros2 topic pub -r 5 /system/operation_mode/state autoware_adapi_v1_msgs/msg/OperationModeState "{stamp: {sec: 0, nanosec: 0},
  mode: 2,
  is_autoware_control_enabled: true,
  is_in_transition: false,
  is_stop_mode_available: true,
  is_autonomous_mode_available: true,
  is_local_mode_available: true,
  is_remote_mode_available: true}" >"$LOG_DIR/operation_mode.log" 2>&1 &

PIDS+=($!)

sleep 2

echo "[3/10] Temporary base_link -> imu_link TF..."

ros2 run tf2_ros static_transform_publisher \
--x 0 --y 0 --z 0 \
--roll 0 --pitch 0 --yaw 0 \
--frame-id base_link \
--child-frame-id imu_link \
>"$LOG_DIR/imu_tf.log" 2>&1 &

PIDS+=($!)

sleep 1


# ----------------------------------------------------------
# IMU CORRECTOR
# ----------------------------------------------------------

echo "[4/10] IMU corrector..."

ros2 launch autoware_imu_corrector \
imu_corrector.launch.xml \
input_topic:=/sensing/imu/tamagawa/imu_raw \
output_topic:=/sensing/imu/imu_data \
>"$LOG_DIR/imu_corrector.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# VELOCITY ADAPTER
# ----------------------------------------------------------

echo "[5/10] Velocity adapter..."

python3 \
"$HOME/driftmier_feasibility/configs/oxts_velocity_to_report_localization.py" \
>"$LOG_DIR/velocity_adapter.log" 2>&1 &

PIDS+=($!)

sleep 1


# ----------------------------------------------------------
# VEHICLE VELOCITY CONVERTER
# ----------------------------------------------------------

echo "[6/10] Vehicle velocity converter..."

ros2 launch autoware_vehicle_velocity_converter \
vehicle_velocity_converter.launch.xml \
input_vehicle_velocity_topic:=/vehicle/status/velocity_status \
output_twist_with_covariance:=/sensing/vehicle_velocity_converter/twist_with_covariance \
>"$LOG_DIR/velocity_converter.log" 2>&1 &

PIDS+=($!)

sleep 2


# ----------------------------------------------------------
# GNSS POSER
# ----------------------------------------------------------

echo "[7/10] GNSS poser..."

ros2 run autoware_gnss_poser gnss_poser \
--ros-args \
-p use_sim_time:=true \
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

sleep 2


# ----------------------------------------------------------
# GYRO ODOMETER
# ----------------------------------------------------------

echo "[8/10] Gyro odometer..."

ros2 run autoware_gyro_odometer \
autoware_gyro_odometer_node \
--ros-args \
--params-file "$HOME/autoware/install/autoware_gyro_odometer/share/autoware_gyro_odometer/config/gyro_odometer.param.yaml" \
-p use_sim_time:=true \
-p output_frame:=base_link \
-r 'vehicle/twist_with_covariance:=/sensing/vehicle_velocity_converter/twist_with_covariance' \
-r 'imu:=/sensing/imu/imu_data' \
-r 'twist_with_covariance:=/localization/twist_estimator/twist_with_covariance' \
>"$LOG_DIR/gyro_odometer.log" 2>&1 &

PIDS+=($!)

sleep 3


# ----------------------------------------------------------
# EKF
# ----------------------------------------------------------

echo "[9/10] EKF localizer..."

ros2 launch autoware_ekf_localizer \
ekf_localizer.launch.xml \
input_initial_pose_name:=/initialpose3d \
input_trigger_node_service_name:=/localization/pose_twist_fusion_filter/trigger_node \
input_pose_with_cov_name:=/localization/pose_estimator/pose_with_covariance \
input_twist_with_cov_name:=/localization/twist_estimator/twist_with_covariance \
output_odom_name:=/localization/kinematic_state \
output_pose_name:=/localization/pose \
output_pose_with_covariance_name:=/localization/pose_with_covariance \
output_twist_name:=/localization/twist \
output_twist_with_covariance_name:=/localization/twist_with_covariance \
param_file:="$HOME/autoware/src/launcher/autoware_launch/autoware_launch/config/localization/ekf_localizer.param.yaml" \
>"$LOG_DIR/ekf.log" 2>&1 &

PIDS+=($!)

sleep 2

echo "Switching EKF to bag /clock..."

ros2 param set /ekf_localizer use_sim_time true \
>"$LOG_DIR/ekf_sim_time.log" 2>&1 || true

sleep 1


# ----------------------------------------------------------
# GNSS -> EKF + INITIALIZATION
# ----------------------------------------------------------

echo "[10/10] GNSS -> EKF bridge..."

python3 \
"$HOME/driftmier_feasibility/configs/gnss_to_ekf_bridge.py" \
>"$LOG_DIR/gnss_bridge.log" 2>&1 &

PIDS+=($!)

# Give the GNSS bridge time to publish /initialpose3d first.
sleep 3

echo "Activating EKF after GNSS initialization..."

timeout 6 ros2 service call \
/localization/pose_twist_fusion_filter/trigger_node \
std_srvs/srv/SetBool \
"{data: true}" \
>"$LOG_DIR/ekf_trigger.log" 2>&1 || true

sleep 3



# ----------------------------------------------------------
# ROUTE FEASIBILITY TEST
# ----------------------------------------------------------

echo
echo "================================================"
echo " DRIFTMIER MISSION-PLANNING TEST"
echo "================================================"

echo "[ADAPTER] Starting deterministic route -> trajectory adapter..."

python3 "$HOME/driftmier_feasibility/configs/route_to_trajectory_adapter.py" --ros-args -p use_sim_time:=true >"$LOG_DIR/route_to_trajectory.log" 2>&1 &

PIDS+=($!)

sleep 2

"$HOME/driftmier_feasibility/configs/explicit_lanelet_route_client.py" \

echo
echo "================================================"
echo " DRIFTMIER TRAJECTORY TEST"
echo "================================================"
echo "Waiting up to 30 seconds for /planning/trajectory..."

if timeout 30 ros2 topic echo --once /planning/trajectory >"$LOG_DIR/trajectory_once.txt" 2>&1; then
    echo "RESULT: PASS - Autoware published /planning/trajectory."
    echo
    echo "Trajectory sample:"
    head -40 "$LOG_DIR/trajectory_once.txt"
else
    echo "RESULT: PARTIAL/BLOCKER - no /planning/trajectory received."
    echo "Planning diagnostics will be inspected next."
fi

2>&1 | tee "$LOG_DIR/route_test.log"

echo

# ----------------------------------------------------------
# VERIFY
# ----------------------------------------------------------

python3 - <<'PY'
import math
import time

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile

from geometry_msgs.msg import (
    PoseWithCovarianceStamped,
    TwistWithCovarianceStamped,
)
from nav_msgs.msg import Odometry


rclpy.init()

node = Node("step4_localization_verifier")
qos = QoSProfile(depth=20)

gnss_count = 0
twist_count = 0
odom_count = 0

first_gnss = None
first_twist = None
last_odom = None


def gnss_cb(msg):
    global gnss_count, first_gnss
    gnss_count += 1

    if first_gnss is None:
        first_gnss = msg


def twist_cb(msg):
    global twist_count, first_twist
    twist_count += 1

    if first_twist is None:
        first_twist = msg


def odom_cb(msg):
    global odom_count, last_odom
    odom_count += 1
    last_odom = msg


node.create_subscription(
    PoseWithCovarianceStamped,
    '/sensing/gnss/pose_with_covariance',
    gnss_cb,
    qos,
)

node.create_subscription(
    TwistWithCovarianceStamped,
    '/localization/twist_estimator/twist_with_covariance',
    twist_cb,
    qos,
)

node.create_subscription(
    Odometry,
    '/localization/kinematic_state',
    odom_cb,
    qos,
)


start = time.monotonic()

while time.monotonic() - start < 8.0:
    rclpy.spin_once(node, timeout_sec=0.05)


print()
print("=============== RESULTS ===============")

print("GNSS map poses received:       ", gnss_count)
print("Gyro-odometer twists received: ", twist_count)
print("EKF kinematic states received: ", odom_count)


if first_gnss:
    p = first_gnss.pose.pose.position

    print()
    print("GNSS POSE:")
    print("  x:", p.x)
    print("  y:", p.y)
    print("  z:", p.z)


if first_twist:
    t = first_twist.twist.twist

    print()
    print("GYRO ODOMETER:")
    print("  frame_id:", first_twist.header.frame_id)
    print("  linear.x:", t.linear.x)
    print("  angular.z:", t.angular.z)


if last_odom:
    p = last_odom.pose.pose.position
    q = last_odom.pose.pose.orientation
    t = last_odom.twist.twist

    values = [
        p.x, p.y, p.z,
        q.x, q.y, q.z, q.w,
        t.linear.x,
        t.angular.z,
    ]

    print()
    print("EKF KINEMATIC STATE:")
    print("  frame_id:", last_odom.header.frame_id)
    print("  child_frame_id:", last_odom.child_frame_id)

    print("  x:", p.x)
    print("  y:", p.y)
    print("  z:", p.z)

    print(
        "  orientation:",
        q.x, q.y, q.z, q.w
    )

    print("  linear.x:", t.linear.x)
    print("  angular.z:", t.angular.z)

    print(
        "  all finite:",
        all(math.isfinite(v) for v in values)
    )


print()

if gnss_count == 0:
    print("RESULT: FAIL - GNSS pose unavailable.")

elif twist_count == 0:
    print(
        "RESULT: PARTIAL PASS - GNSS works, "
        "but IMU+velocity gyro odometry failed."
    )

elif odom_count == 0:
    print(
        "RESULT: PARTIAL PASS - GNSS and gyro odometry work, "
        "but EKF produced no kinematic state."
    )

else:
    print(
        "RESULT: PASS - GNSS + IMU + velocity successfully "
        "produced an Autoware EKF kinematic state WITHOUT NDT."
    )


node.destroy_node()
rclpy.shutdown()
PY


echo
echo "=============== GYRO ODOMETER LOG ==============="
tail -25 "$LOG_DIR/gyro_odometer.log" || true

echo
echo "=============== EKF LOG ==============="
grep -Ei \
'error|warn|mahalanobis|delay|initial' \
"$LOG_DIR/ekf.log" \
| tail -40 || true

echo
echo "=============== GNSS LOG ==============="
tail -15 "$LOG_DIR/gnss_poser.log" || true

echo
echo "Logs saved in:"
echo "$LOG_DIR"

