# Autoware-CARLA Integration Gap List

## Working integration
- Autoware launches successfully with CycloneDDS.
- CARLA 0.9.15 Town01 is working.
- Fixed ego spawn is working and repeatable.
- Saved route is working.
- Autonomous driving reaches ARRIVED.
- 16-topic rosbag recorded.
- Video evidence captured.
- Collision monitor reported 0 collision events.
- Smoke-test artifact generated.

## Required changes
- Use `rmw_cyclonedds_cpp`.
- Use fixed CARLA spawn instead of `spawn_point=None`.
- EKF parameter changed:
  `twist_measurement.max_twist_queue_size: 2 -> 5`

## Remaining gap
Two brief `MRM_OPERATING / EMERGENCY_STOP` events occurred during the recorded autonomous run.

Associated diagnostic:
- `localization: ekf_localizer`
- `twist topic is delay`
- `mahalanobis distance of twist topic is large`

The vehicle still completed the route successfully.

Source inspection suggests this may be an EKF diagnostic-handling issue when the twist queue is empty, rather than a confirmed delayed/outlier measurement.

This remains documented as an open gap and is not required to complete the current deliverables.

## Other non-blocking diagnostics
- gyro bias covariance warning
- manual/local heartbeat missing
- manual/remote heartbeat missing
- vehicle door state unknown
- occasional control validation latency
- PointCloud `is_dense` warning

## Smoke-test result
Latest report:

`~/autoware_carla_deliverables/evidence/20260925T184622Z/smoke_test_FAIL_20260925T194736Z.txt`

Result:
- Localization: PASS
- Trajectory: PASS
- Control command: PASS
- Vehicle status: PASS
- Diagnostics: FAIL
- Overall: FAIL

First blocking issue:
`Localization diagnostic WARN from ekf_localizer caused brief MRM_OPERATING / EMERGENCY_STOP activity.`

## Current status
- Autoware launch: COMPLETE
- Driving evidence: COMPLETE
- Smoke-test artifact: COMPLETE
- Gap list: COMPLETE
- Final documentation/package: REMAINING
