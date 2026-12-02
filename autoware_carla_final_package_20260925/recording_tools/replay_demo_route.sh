#!/usr/bin/env bash
# Call only when localization is initialized, the car is stopped, and routing
# is UNSET after a clean launch. Does not clear an existing route or engage Auto.
set -eo pipefail
source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_TYPE="$(ros2 service type /api/routing/set_route_points)"
if [ -z "$SERVICE_TYPE" ]; then
  echo "Route service was not discovered. Check the running Autoware launch." >&2
  exit 2
fi
# Quote the YAML as one argument. A successful CLI exit alone does not prove
# service success: inspect response status.success in the printed result.
timeout 30s ros2 service call /api/routing/set_route_points \
  "$SERVICE_TYPE" "$(cat -- "$SCRIPT_DIR/town01_route_request.yaml")"
