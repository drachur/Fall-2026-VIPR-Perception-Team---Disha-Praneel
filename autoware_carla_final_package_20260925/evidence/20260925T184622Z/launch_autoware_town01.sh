#!/usr/bin/env bash

# Do NOT use "set -u" here.
# ROS 2 Humble setup.bash references some variables before they are defined.
set -eo pipefail

echo "=== Autoware + CARLA Town01 Launcher ==="

# ROS 2
source /opt/ros/humble/setup.bash

# Autoware workspace
source "$HOME/autoware/install/setup.bash"

# DDS middleware: CycloneDDS (FastDDS dropped composable-node load replies,
# leaving LiDAR/localization filters unloaded and localization stuck initializing)
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# CUDA 12.8
export PATH="/usr/local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ACADOS
export ACADOS_SOURCE_DIR="/opt/acados"
export CMAKE_PREFIX_PATH="/opt/acados${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="/opt/acados/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

MAP_PATH="$HOME/autoware_data/maps/Town01"

echo
echo "ROS distro:        ${ROS_DISTRO:-unknown}"
echo "Autoware workspace: $HOME/autoware"
echo "Map:               $MAP_PATH"
echo "Vehicle model:     sample_vehicle"
echo "Sensor model:      carla_sensor_kit"
echo "Simulator:         carla"
echo "RMW:               $RMW_IMPLEMENTATION"
echo

# Basic checks
if [ ! -d "$MAP_PATH" ]; then
    echo "ERROR: Town01 map directory does not exist:"
    echo "  $MAP_PATH"
    exit 1
fi

if ss -ltn 2>/dev/null | grep -q ':2000'; then
    echo "CARLA detected on port 2000."
else
    echo "WARNING: Nothing appears to be listening on CARLA port 2000."
    echo "Start CARLA first in another terminal."
fi

echo
echo "Launching Autoware..."
echo

exec ros2 launch autoware_launch e2e_simulator.launch.xml \
    map_path:="$MAP_PATH" \
    vehicle_model:=sample_vehicle \
    sensor_model:=carla_sensor_kit \
    simulator_type:=carla \
    spawn_point:="229.781677,2.020112,0.300000,0.000000,0.000000,-0.000092"
