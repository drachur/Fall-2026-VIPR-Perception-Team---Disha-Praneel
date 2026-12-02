#!/usr/bin/env bash
# Run with bash record_demo_bag.sh /absolute/path/to/new/run_directory
# Stop with Ctrl+C after arrival and the post-arrival observation period.
set -eo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: bash record_demo_bag.sh RUN_DIRECTORY" >&2
  exit 2
fi
source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$(realpath -e -- "$1")"
if [ ! -d "$RUN_DIR" ] || [ -e "$RUN_DIR/rosbag" ]; then
  echo "Use an existing run directory without a rosbag subdirectory." >&2
  exit 2
fi
cp -- "$SCRIPT_DIR/recording_qos.yaml" "$RUN_DIR/recording_qos.yaml"
echo "Recording the 16 requested topics to: $RUN_DIR/rosbag"
echo "Keep recording through ARRIVED and at least 10 seconds afterward."
exec ros2 bag record \
  --qos-profile-overrides-path "$RUN_DIR/recording_qos.yaml" \
  -o "$RUN_DIR/rosbag" \
  /tf_static \
  /api/fail_safe/mrm_state \
  /tf \
  /clock \
  /rosout \
  /diagnostics \
  /localization/initialization_state \
  /control/command/control_cmd \
  /planning/trajectory \
  /localization/kinematic_state \
  /planning/mission_planning/route \
  /api/routing/state \
  /vehicle/status/velocity_status \
  /api/operation_mode/state \
  /api/motion/state \
  /api/localization/initialization_state
