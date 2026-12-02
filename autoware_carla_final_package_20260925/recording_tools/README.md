# Town01 recording tools — 2026-09-25

This kit supports the existing CARLA 0.9.15 / ROS 2 Humble / CycloneDDS demo.
It supplements the existing `check_carla_spawn.py` and `review_autoware_bag.py`.

## Verified setup

- Fixed CARLA spawn index 148: `229.781677,2.020112,0.300000,0,0,-0.000092`.
- Two clean launches passed the spawn check with 0.002142 m XY error.
- Live EKF `twist_measurement.max_twist_queue_size` remains 5; driving validation is pending.
- Localization initialized; a non-empty trajectory and autonomous availability were observed.
- Exact ROS map goal is preserved in `town01_route_request.yaml`. It is about 126 m from the recorded route start, measured as straight-line distance, not path length.
- Original route: `~/autoware_carla_deliverables/routes/town01_spawn148_20260925T182825Z/route.yaml`.

## Files

- `record_demo_bag.sh RUN_DIRECTORY`: sources the installed ROS environment and records the required 16 topics. Ctrl+C finalizes the bag.
- `recording_qos.yaml`: explicit retained-message settings for the mission route and static TF. The mission-route setting matches the successful live capture.
- `monitor_carla_run.py RUN_DIRECTORY`: attaches one collision sensor to the existing stopped ego and records collision events and vehicle snapshots. It never advances the simulation clock or commands motion. Wait for `MONITOR READY`; stop with Ctrl+C after arrival and ten seconds of post-arrival observation. Its cleanup destroys only the sensor it created.
- `town01_route_request.yaml`: replay request using the exact captured map-frame goal, empty intermediate waypoints, and goal modification disabled. Zero timestamp requests latest available transforms. Do not republish the original route's old UUID or timestamp.
- `replay_demo_route.sh`: submit that request after a future clean launch, initialized localization, and routing UNSET. It does not clear a route or engage autonomy. Inspect `status.success` in the response; CLI exit status alone is insufficient. API replay of this saved request has not yet been verified.

## Recording sequence

1. Keep CARLA and Autoware running at the fixed spawn, with the selected route and the car stopped.
2. Create a new timestamped run directory under `~/autoware_carla_deliverables/evidence/` and copy the saved route and current launch/EKF configuration into it.
3. Run the spawn checker into that directory for the pre-drive evidence.
4. In a separate terminal run `python3 monitor_carla_run.py RUN_DIRECTORY`; wait for `MONITOR READY`.
5. In another terminal run `bash record_demo_bag.sh RUN_DIRECTORY`; confirm recorder startup and topic subscriptions.
6. Start screen recording with CARLA and RViz visible; capture initialized localization and the planned route.
7. Engage through the normal RViz Auto / Accept Start controls. Record the entire drive to ARRIVED without manual vehicle control.
8. Continue all recordings for at least ten seconds after arrival and standstill.
9. Stop the rosbag with Ctrl+C, then the CARLA monitor with Ctrl+C, and stop the screen recording. Keep CARLA and Autoware running for evidence review.
10. Save the video in the same run directory. Run the existing offline rosbag reviewer, inspect the collision summary, and check that all 16 topics are present.

## Interpretation

`carla_monitor_summary.json` records whether monitoring completed, its simulation-time coverage, collision events, and errors. `NO_COLLISION_EVENTS_OBSERVED` is evidence within that monitored interval; it does not establish route completion or absence of MRM events. Match coverage to the autonomous interval in the bag. Callback errors, a monitor crash, or an incomplete interval prevent a clean collision-evidence result. Frame gaps concern sampled vehicle telemetry and are reported explicitly.

These scripts have had syntax and offline checks. Full live recording, API goal replay, final driving acceptance, and coworker reproduction remain to be validated. The EKF queue adjustment is still a hypothesis pending the recorded drive.

## References

- CARLA 0.9.15 collision sensor: https://carla.readthedocs.io/en/0.9.15/ref_sensors/#collision-detector
- CARLA 0.9.15 synchrony: https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/
- ROS 2 Humble bag QoS overrides: https://docs.ros.org/en/humble/How-To-Guides/Overriding-QoS-Policies-For-Recording-And-Playback.html
