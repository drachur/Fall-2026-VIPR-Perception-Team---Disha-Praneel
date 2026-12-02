#!/usr/bin/env bash
set +u

ROOT="$HOME/driftmier_feasibility"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/Driftmier_Final_Deliverables_$STAMP"
REPORT_PATH="${1:-}"

mkdir -p "$OUT"/{01_inventory,02_maps,03_configs_and_scripts,04_logs,05_demo_and_screenshots,06_report}

copy_file() {
  local src="$1" dst="$2"
  if [[ -f "$src" ]]; then
    cp -a "$src" "$dst/"
    echo "COPIED: $src"
  else
    echo "MISSING (okay if not created): $src"
  fi
}

copy_dir_contents() {
  local src="$1" dst="$2"
  if [[ -d "$src" ]]; then
    mkdir -p "$dst"
    cp -a "$src"/. "$dst/"
    echo "COPIED DIR: $src"
  else
    echo "MISSING DIR (okay if not created): $src"
  fi
}

echo "=============================================="
echo " Packaging Driftmier final deliverables"
echo "=============================================="

# 1) Inventory / bag metadata notes
copy_dir_contents "$ROOT/inventory" "$OUT/01_inventory"

# Add bag metadata directly if available.
if [[ -d "$ROOT/bag_aug05/drive_20260805_150756" ]]; then
  {
    echo "Selected recording: $ROOT/bag_aug05/drive_20260805_150756"
    echo "Known feasibility-study facts:"
    echo "- Approx. size: 7.4 GiB"
    echo "- Duration: 188.634 s"
    echo "- LiDAR: /lidar/points (~10 Hz)"
    echo "- OXTS: /oxts/fix, /oxts/imu, /oxts/velocity (~100 Hz)"
    echo "- TF: /tf and /tf_static"
    echo "- Cameras: ~10 Hz"
    echo ""
    echo "ros2 bag info output:"
    source /opt/ros/humble/setup.bash 2>/dev/null || true
    ros2 bag info "$ROOT/bag_aug05/drive_20260805_150756" 2>&1 || true
  } > "$OUT/01_inventory/selected_bag_inventory.txt"
fi

# 2) Maps
copy_file "$ROOT/autoware_map_aug05/lanelet2_map.osm" "$OUT/02_maps"
copy_file "$ROOT/autoware_map_aug05/map_projector_info.yaml" "$OUT/02_maps"
copy_dir_contents "$ROOT/maps" "$OUT/02_maps/additional_maps"

# 3) Configs and run scripts
copy_dir_contents "$ROOT/configs" "$OUT/03_configs_and_scripts/configs"
for f in "$ROOT"/run_step4_*.sh; do
  [[ -f "$f" ]] && cp -a "$f" "$OUT/03_configs_and_scripts/"
done

# 4) Logs and trajectory evidence
copy_dir_contents "$ROOT/logs" "$OUT/04_logs"
copy_file "$ROOT/logs/step4_route/trajectory_once.txt" "$OUT/04_logs"
copy_file "$ROOT/logs/step4_route/route_to_trajectory.log" "$OUT/04_logs"

# 5) Screenshots/demo artifacts
copy_dir_contents "$ROOT/screenshots" "$OUT/05_demo_and_screenshots"
copy_dir_contents "$ROOT/demo" "$OUT/05_demo_and_screenshots/demo"

# 6) Optional report copied from a path you provide
if [[ -n "$REPORT_PATH" ]]; then
  if [[ -f "$REPORT_PATH" ]]; then
    cp -a "$REPORT_PATH" "$OUT/06_report/"
    echo "COPIED REPORT: $REPORT_PATH"
  else
    echo "REPORT PATH NOT FOUND: $REPORT_PATH"
  fi
fi

cat > "$OUT/README.md" <<'EOF'
# Driftmier Data, CARLA, and Autoware - Final Deliverables

## Objective
Validate one Driftmier recording and build a reproducible feasibility test across ROS 2 replay, sensor interfaces, mapping, localization, planning, and CARLA readiness.

## Selected Recording
- `drive_20260805_150756`
- Approx. 7.4 GiB
- Duration: 188.634 s
- Chosen because its GNSS coordinates match the Driftmier Lanelet2 map.
- The initially inspected July 13 recording was rejected because its GNSS location did not match the map.

## Final Feasibility Matrix

| Stage | Result |
|---|---|
| ROS 2 bag replay | PASS |
| Camera replay | PASS |
| LiDAR replay / preprocessing | PASS |
| TF / calibration inspection | PASS |
| Lanelet2 map loading | PASS |
| GNSS projection | PASS |
| IMU integration | PASS |
| Velocity integration | PASS |
| EKF localization without NDT | PASS |
| Autoware mission routing | PASS |
| Explicit route 330 -> 337 -> 344 | PASS |
| `/planning/trajectory` interface | PASS via route-to-trajectory adapter |
| Native NDT localization | BLOCKED - no matching PCD |
| Native `path_generator` | BLOCKED - Driftmier route/path geometry compatibility |
| Driftmier CARLA closed loop | BLOCKED - no matching CARLA/OpenDRIVE scene |

## Final Trajectory Evidence
The feasibility adapter received route IDs `[330, 337, 344]` and built a 111-point, 418.5 m trajectory. The test captured a real `autoware_planning_msgs/Trajectory` message on `/planning/trajectory`.

## Important Limitations
- Temporary feasibility transforms were used where real sensor extrinsics were unavailable.
- Lanelet2-derived heading was used as a feasibility substitute for a true GNSS/INS heading source.
- The trajectory adapter proves the downstream Autoware trajectory interface can be populated; it is not a native `path_generator` success.
- Full NDT and Driftmier closed-loop CARLA tests require external assets that were not available.

## Folder Guide
- `01_inventory/` - bag selection and metadata
- `02_maps/` - Lanelet2 and map projection files
- `03_configs_and_scripts/` - adapters and reproducible launch/test scripts
- `04_logs/` - localization, routing, planning, and trajectory evidence
- `05_demo_and_screenshots/` - RViz / terminal screenshots and demo artifacts
- `06_report/` - final written report
EOF

cat > "$OUT/REPLAY_AND_LAUNCH_NOTES.md" <<'EOF'
# Replay and Launch Notes

## Environment
- Ubuntu 22.04
- ROS 2 Humble
- Autoware workspace under `~/autoware`
- CARLA 0.9.15 baseline validated with Town01

## Core setup
```bash
source /opt/ros/humble/setup.bash
source "$HOME/autoware/install/setup.bash"
```

## Selected Driftmier bag
```bash
ros2 bag info ~/driftmier_feasibility/bag_aug05/drive_20260805_150756
```

## Incremental feasibility tests
Run the dedicated scripts in `03_configs_and_scripts/`, including:
- `run_step4_lidar_pipeline.sh`
- `run_step4_imu_pipeline_tf_test.sh` (if present)
- `run_step4_gnss_pipeline.sh` (if present)
- `run_step4_velocity_pipeline.sh`
- `run_step4_localization_pipeline.sh`
- `run_step4_route_pipeline.sh`
- `run_step4_trajectory_pipeline.sh`

## Final trajectory test
The final trajectory test uses:
- Driftmier Lanelet2 map
- EKF localization from GNSS + IMU + velocity
- Explicit lanelet route `330 -> 337 -> 344`
- `route_to_trajectory_adapter.py` to verify `/planning/trajectory`

Evidence should include:
- `route_to_trajectory.log`
- `trajectory_once.txt`
- terminal output showing route accepted and trajectory PASS

## Known blockers
1. No matching Driftmier PCD -> NDT cannot be validated.
2. Installed native `path_generator` does not successfully process the Driftmier route geometry.
3. No Driftmier CARLA/OpenDRIVE scene -> no closed-loop Driftmier CARLA test.
EOF

cat > "$OUT/FEASIBILITY_VERDICT.txt" <<'EOF'
FEASIBILITY VERDICT: FEASIBLE WITH DOCUMENTED BLOCKERS

The selected Driftmier recording can be replayed and integrated through sensor adaptation,
Lanelet2 map projection, GNSS/IMU/velocity-based EKF localization, Autoware mission routing,
and the standard Autoware trajectory interface.

PASS:
- ROS 2 replay
- camera / LiDAR / TF / calibration inspection
- Driftmier Lanelet2 map loading and projection
- LiDAR preprocessing
- GNSS, IMU, and vehicle velocity integration
- EKF localization without NDT
- mission route generation
- explicit route 330 -> 337 -> 344
- trajectory interface publication via adapter (111 points, 418.5 m)

BLOCKED:
- Native NDT localization: no matching PCD map
- Native path generation: installed path_generator / Driftmier route geometry compatibility
- Driftmier closed-loop CARLA: no matching CARLA/OpenDRIVE scene

These blockers are external-data / compatibility findings and are part of the feasibility result.
EOF

# checksums for reproducibility
if command -v sha256sum >/dev/null 2>&1; then
  (
    cd "$OUT" || exit 1
    find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
  )
fi

# package
if command -v zip >/dev/null 2>&1; then
  (cd "$(dirname "$OUT")" && zip -qr "$(basename "$OUT").zip" "$(basename "$OUT")")
  ARCHIVE="$OUT.zip"
else
  tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
  ARCHIVE="$OUT.tar.gz"
fi

echo
echo "=============================================="
echo " DONE"
echo " Folder:  $OUT"
echo " Archive: $ARCHIVE"
echo "=============================================="
echo
echo "Before submission, add any required Praneel coordination note if that assignment item was completed."
