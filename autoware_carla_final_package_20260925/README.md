# Autoware + CARLA Town01 Closed-Loop Demo

## Versions

- CARLA: 0.9.15
- Autoware commit: `79446c04f354b0e19c5f3c6093d15c9b6b3a53f5`
- ROS 2 middleware: CycloneDDS
- Map: Town01
- Ego vehicle: `vehicle.toyota.prius`

## Working launch configuration

Canonical launch script:

```text
~/autoware_carla_deliverables/launch_autoware_town01_fixed.sh
```

Fixed CARLA spawn:

```text
229.781677,2.020112,0.300000,0.000000,0.000000,-0.000092
```

ROS terminals should use:

```bash
source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

## Evidence run

Primary evidence:

```text
~/autoware_carla_deliverables/evidence/20260925T184622Z/
```

Results:

- Autonomous control established
- Route reached ARRIVED
- Localization remained initialized
- 16 requested ROS topics recorded
- Zero CARLA collision events observed
- RViz + CARLA video captured

Video:

```text
evidence/20260925T184622Z/autoware_carla_demo_20260925.webm
```

Rosbag:

```text
evidence/20260925T184622Z/rosbag/
```

Saved route:

```text
evidence/20260925T184622Z/route.yaml
```

Offline run review:

```text
evidence/20260925T184622Z/run_review_20260925T185513_383124Z.txt
```

## Smoke test

Report:

```text
evidence/20260925T184622Z/smoke_test_FAIL_20260925T194736Z.txt
```

Results:

- Localization: PASS
- Trajectory: PASS
- Control command: PASS
- Vehicle status: PASS
- Diagnostics: FAIL
- Overall: FAIL

The FAIL is caused by two brief localization/EKF diagnostic events that triggered `MRM_OPERATING / EMERGENCY_STOP`.

The vehicle nevertheless completed the autonomous route and reached ARRIVED.

## Known gaps

See:

```text
autoware_carla_gap_list.md
```

The remaining EKF/MRM diagnostic issue is documented as an open gap and was not required to demonstrate the working closed-loop integration.

## Supporting tools

- `check_carla_spawn.py`
- `review_autoware_bag.py`
- `make_smoke_test_report.py`
- `recording_tools/`

## Deliverable status

- Autoware launch: COMPLETE
- Driving evidence: COMPLETE
- Smoke-test artifact: COMPLETE
- Gap list: COMPLETE
- Final documentation: COMPLETE
EOF
