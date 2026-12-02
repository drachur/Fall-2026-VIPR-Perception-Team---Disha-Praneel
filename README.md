# VIPR Perception — Fall 2026

**Disha & Praneel · Project archive and starting guide for the next student team**

This repository brings together work on Autoware integration, CARLA simulation, LiDAR acceleration on the AMD Kria KR260, roadside camera/LiDAR calibration, and ZED X stereo-camera verification. It contains source code, experiment scripts, reports, and selected evidence from the Fall 2026 work.

**Start by choosing one project below and reproducing one recorded result.** These projects use different machines, environments, and datasets; there is no single command that launches the whole repository.

> **Handoff updated: December 2, 2026.** Results below describe the archived experiments, not a fresh validation of every system. Raw bags, the large roadside video, compiled accelerator models, build directories, credentials, and local settings are not included. Some scripts still use paths from the original lab machines.

## Start here

1. **Choose a workstream** using the directory guide below.
2. **Read its latest handoff and inspect its evidence** before changing code. For KR260, start with the November 20 handoff, then the November 19 notes; some older summaries contain superseded measurements.
3. **Confirm the machine and missing inputs.** Locate the lab's original recordings, model weights, maps, and hardware setup with the continuing team or lab supervisor. Their storage/access arrangements are not defined by this repository.
4. **Reproduce a small baseline.** The KR260 CPU raster tests are a useful starting point without a board. Other workstreams require the relevant simulator, recording, or camera.
5. **Record what you changed and what you measured.** Keep a dated report with the Git commit, environment, input data, commands, and results so the next student can repeat it.

To make a new checkout:

```bash
git clone https://github.com/drachur/Fall-2026-VIPR-Perception-Team---Disha-Praneel.git vipr-perception
cd vipr-perception
```

If you already have the repository, use that checkout. Paths in this README are relative to the repository root unless stated otherwise.

## Directory guide

| Directory | What is inside | Where to begin |
|---|---|---|
| [`driftmier_feasibility/`](driftmier_feasibility/) | Recorded-data integration experiments: GNSS, IMU, velocity, LiDAR, localization, routing, and trajectory adapters for Autoware; Lanelet2 maps and screenshots. | [Final feasibility report](driftmier_feasibility/Driftmier_Feasibility_Final_Report.docx), then the `run_step4_*.sh` scripts. |
| [`autoware_carla_final_package_20260925/`](autoware_carla_final_package_20260925/) | CARLA Town01 closed-loop demo, launcher, recording/review tools, saved route, video, and diagnostic evidence. | [Project README](autoware_carla_final_package_20260925/README.md) and [open gaps](autoware_carla_final_package_20260925/autoware_carla_gap_list.md). |
| [`kr260-lidar-accel/`](kr260-lidar-accel/) | Reusable LiDAR-to-BEV rasterizer, TransFuser/InterFuser adapters, FPGA/HLS code, DPU tools, tests, and board measurements. | [Latest handoff](kr260-lidar-accel/HANDOFF_2026-11-20.txt) and [cumulative handoff](kr260-lidar-accel/HANDOFF.txt). |
| [`calib_work/`](calib_work/) | LiDAR research verification: GPS tracks, roadside-camera calibration, antenna-offset estimation, camera/LiDAR projection checks, and saved overlays. | [`cam02_vehicle/`](calib_work/cam02_vehicle/), [`lidar/`](calib_work/lidar/), and the calibration workflow below. |
| [`zedx_field_test/`](zedx_field_test/) | Field-test kit split into Jetson camera/detection tools and PC capture/analysis tools. | [`jetson/`](zedx_field_test/jetson/) for hardware work; [`pc/`](zedx_field_test/pc/) for orchestration and analysis. |
| [`zed_verify_20261023_195657/`](zed_verify_20261023_195657/) | October 23 ZED verification outputs: stereo images, depth visualizations, valid-depth masks, and timing/quality measurements. | [`verify.json`](zed_verify_20261023_195657/verify.json). This is an evidence snapshot, not an application. |
| [`more_ZED_files/`](more_ZED_files/) | Additional copies of the inventory, stereo verification, spoken-cue capture, measurement, and plotting scripts. | [Script guide below](#zed-x-stereo-camera-and-range-verification). |
| [`Driftmier_Final_Deliverables_20261103_172551/`](Driftmier_Final_Deliverables_20261103_172551/) | The requested timestamped package contains two recording-inventory text files. | [`01_inventory/`](Driftmier_Final_Deliverables_20261103_172551/01_inventory/). The fuller code/report collection is in `driftmier_feasibility/`. |

## What was demonstrated—and what remains open

| Workstream | Archived evidence | Next useful milestone |
|---|---|---|
| Autoware + CARLA | The September 25 report records autonomous arrival in Town01 and no collision events in the monitored run. The overall smoke test **failed diagnostics**, with two brief MRM/emergency-stop events. | Reproduce the route and resolve or characterize the EKF/twist diagnostic events. Route completion alone does not establish a clean smoke test. |
| KR260 accelerator | The November 20 handoff records **263 passing pytest tests**, **52/52 HLS C-simulation cases**, and **4/4 dense RTL co-simulation cases**. | Improve AXI memory traffic, verify place-and-route timing, integrate the raster kernel with the DPU, and measure it on the board. |
| Driftmier integration | Separate sensor, localization, route, and trajectory feasibility scripts plus a final report are retained. | Restore the recording and Autoware environment, audit paths/frames, and reproduce each stage before combining them. |
| Calibration / LiDAR verification | Calibration parameters, residuals, GPS-derived tracks, LiDAR maps, and camera overlays are retained. | Reproduce the projection checks and quantify alignment on additional frames or recordings. |
| ZED X | The October 23 snapshot captured 30/30 frames in each flip setting, but only about **1.5% / 5.9% valid depth** and **8.6 measured FPS** despite a 30 FPS setting. | Establish a repeatable depth/range baseline under documented lighting, mounting, and SDK settings; do not treat this early snapshot as final camera performance. |

## KR260 LiDAR acceleration

The accelerator project adapts LiDAR preprocessing for **TransFuser 2022** and **InterFuser**. A BEV (bird's-eye-view) rasterizer converts point clouds into model inputs; the DPU executes supported neural-network subgraphs, while host code handles the remaining operations.

### Read in this order

1. [November 20 handoff](kr260-lidar-accel/HANDOFF_2026-11-20.txt): latest HLS/RTL results and the next kernel tasks.
2. [November 19 handoff](kr260-lidar-accel/HANDOFF_2026-11-19.txt): trained-model quantization, corrected camera sizes, and host/board split measurements.
3. [Integration note](kr260-lidar-accel/NOTE_FOR_DISHA_2026-11-19.txt): cross-team changes and candidate-model evaluation.
4. [Adapter contract](kr260-lidar-accel/docs/adapter_contract.md) and [measurement protocol](kr260-lidar-accel/docs/measurement_protocol.md): input semantics and benchmark boundaries.
5. [Run manifest](kr260-lidar-accel/manifest/run_manifest.yaml): recorded toolchain, board, and model revisions. This manifest predates the latest handoff and still has incomplete or stale fields; reconcile it before a new benchmark.

### First exercise: CPU checks, no KR260 required

On a Linux development machine with Python, `venv`, `make`, and `g++` available:

```bash
cd kr260-lidar-accel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pyyaml pytest

# Compare the Python rasterizer with the upstream reference arithmetic.
python -m pytest -q tests/test_golden.py

# Run the C++ rasterizer against the supplied test vectors.
make -C hls csim
```

This is a minimal environment for those checks, not the full board or model-compilation environment. Freeze the dependency versions after reproducing your baseline. Broader tests and deployment require additional dependencies and artifacts documented in the handoffs.

**README verification, December 2, 2026:** the two checks above were rerun in the existing development environment: 49 Python tests passed and 52/52 C++ raster cases passed. This does not revalidate the board, RTL flow, trained models, or driving experiments.

| Path | Role |
|---|---|
| `golden/` and `configs/adapters/` | Python reference rasterization and model-specific input contracts. |
| `hls/` and `hls/vectors/` | C++ raster kernel, testbench, HLS flow, and supplied expected outputs. |
| `host/` | C++ glue functions and CPU fallbacks. |
| `tests/` and `reference/` | Correctness checks and saved reference tensors. |
| `board/` and `tools/` | Board execution, profiling, quantization, compilation, and error-analysis tools. |
| `reports/`, `results/`, and `bench/` | Experiment interpretation, measured records, and benchmark harnesses. |
| `third_party/` | Upstream reference source with its original license files. |

**Interpret measurements carefully.** The November 20 raster latency of approximately 3.4–3.7 ms is from RTL co-simulation at a nominal 300 MHz; it is not an on-board FPGA measurement and did not yet beat the approximately 3.0 ms A53 software baseline. Timing closure and full-system speedup remain open.

The November 19 notes correct the older InterFuser perception figure from 65.92 ms to 48.6 ms for the corrected camera sizes in the random-weight benchmark. Do not mix that result with trained-model measurements or whole-pipeline latency. The trained candidate's driving impact still needs closed-loop evaluation.

**Board handoff details:** read the documented overlay-loading procedure before starting DPU programs after a reboot. Do not use `rsync --delete` against the shared KR260 workspace; the handoff identifies other students' files that exist there. Confirm the current board state rather than assuming the November state still applies.

The original `build/` tree, `.xmodel`/`.onnx`/checkpoint files, and generated binaries are excluded from Git. Handoff commands that reference those paths require recovery or rebuilding first. The tracked [`hls/run_hls.tcl`](kr260-lidar-accel/hls/run_hls.tcl) exists; the shorter `build/hls_2022.1/run_all.tcl` flow mentioned in the handoff is not part of this checkout.

## Autoware + CARLA simulation

The archived setup used **CARLA 0.9.15**, **ROS 2 Humble**, **CycloneDDS**, Town01, and Autoware commit `79446c04f354b0e19c5f3c6093d15c9b6b3a53f5`.

Start with the [package README](autoware_carla_final_package_20260925/README.md), then inspect:

- [Fixed-spawn launcher](autoware_carla_final_package_20260925/launch_autoware_town01_fixed.sh).
- [Recorded-run evidence](autoware_carla_final_package_20260925/evidence/20260925T184622Z/), including the demo video, route, run review, and failed smoke-test report.
- [Recording and replay instructions](autoware_carla_final_package_20260925/recording_tools/README.md).
- [EKF/MRM gap list](autoware_carla_final_package_20260925/autoware_carla_gap_list.md).

Before launching, restore the Autoware workspace and Town01 map and inspect the script's ROS, CUDA, ACADOS, and map paths. Start CARLA separately. Once those prerequisites match your machine, the package entry point is:

```bash
# From the repository root, with the simulator/environment prepared:
bash autoware_carla_final_package_20260925/launch_autoware_town01_fixed.sh
```

For a new run, save the configuration, route, diagnostic results, and collision-monitor coverage together. The next team should specifically investigate `ekf_localizer` twist-delay/Mahalanobis warnings and the associated MRM events. The archived rosbag is not included, so offline bag-review commands require the original recording. Older recording-tool notes describe pre-drive status; use the final run review for the completed September 25 experiment.

## Driftmier recorded-data feasibility

Read the [final report](driftmier_feasibility/Driftmier_Feasibility_Final_Report.docx) first. Use the scripts as a progression through the integration layers:

1. **Sensor inputs:** `run_step4_gnss_pipeline.sh`, `run_step4_imu_pipeline.sh`, `run_step4_velocity_pipeline.sh`, and `run_step4_lidar_pipeline.sh`.
2. **Localization:** `run_step4_localization_pipeline.sh`.
3. **Route and trajectory:** `run_step4_route_pipeline.sh` and `run_step4_trajectory_pipeline.sh`.

The [`configs/`](driftmier_feasibility/configs/) directory contains the OXTS, point-cloud, routing, and trajectory adapters. Map assets are in [`autoware_map_aug05/`](driftmier_feasibility/autoware_map_aug05/) and [`maps/`](driftmier_feasibility/maps/).

The [selected recording inventory](Driftmier_Final_Deliverables_20261103_172551/01_inventory/selected_bag_inventory.txt) identifies `drive_20260805_150756`: approximately 188.6 seconds / 7.4 GiB, with `/lidar/points`, `/oxts/fix`, `/oxts/imu`, `/oxts/velocity`, and TF topics.

**Fix paths before running.** Scripts still reference `~/driftmier_feasibility/configs`, `~/driftmier_feasibility/autoware_map_aug05`, and local bag directories. In this repository the project is nested under `driftmier_feasibility/`; changing the working directory alone will not fix those absolute references. Update paths in the scripts and adapters for your checkout and data location. Also inspect `ROS_DOMAIN_ID`, simulated time, topic remaps, and temporary extrinsics. Some launchers terminate existing mission-planner processes, so coordinate with other users on a shared machine.

Keep bag-replay feasibility results distinct from live-vehicle validation. A published route or adapter-generated trajectory is not by itself evidence of a complete validated driving stack.

## Calibration and LiDAR research verification

[`calib_work/`](calib_work/) is the directory for continuing the camera/LiDAR alignment work.

| Subdirectory | What to inspect |
|---|---|
| [`gps/`](calib_work/gps/) and [`scripts/`](calib_work/scripts/) | Extracted tracks, maps, and GPS processing scripts. |
| [`vehicle_target/`](calib_work/vehicle_target/) | Vehicle-based camera calibration, wheel/ground-point annotations, track cache, fitted parameters, and residuals. Start with `fit_vehicle_target.py` and its input/output description. |
| [`lever_arm/`](calib_work/lever_arm/) | GPS-antenna/LiDAR horizontal offset estimation, result JSON, and plots. Height is not estimated by the horizontal-offset method. |
| [`lidar/`](calib_work/lidar/) | Message/TF inspection, BEV map generation, and saved map/viewer outputs. |
| [`cam02_vehicle/`](calib_work/cam02_vehicle/) | Camera refits, ground checks, and `lidar_to_cam02.py`; the `lidar_proj/` outputs show projected points and per-frame transforms. |
| [`frames/`](calib_work/frames/) and [`picker/`](calib_work/picker/) | Camera stills and annotation tools. |

Begin by comparing the saved overlays with the calibration/residual files. Then trace the transform chain: **LiDAR → vehicle frame → GPS/world frame → roadside camera**. Verify timestamps, coordinate conventions, antenna offsets, and image resolution before changing calibration parameters.

The scripts use NumPy/OpenCV and, depending on the task, SciPy, Pillow, or `rosbags`. Several reference `~/calib_work` and the original external SSD. Recover the Oct. 19 bag and roadside video and update those paths before regeneration. Saved images and derived arrays are included; the approximately 25 GB raw video is excluded. Preserve the archived outputs and write new comparisons to a separate dated location.

## ZED X stereo-camera and range verification

Use **`zedx_field_test/jetson/` on the Jetson** and **`zedx_field_test/pc/` on the PC** as the starting layout. `more_ZED_files/` holds additional copies; compare them before editing and avoid letting the copies diverge without documenting which one was deployed.

| Script | Purpose |
|---|---|
| `jetson_inventory.sh` | Capture the Jetson software/hardware inventory. |
| `zed_verify.py` | Capture stereo/depth evidence, flip comparisons, valid-depth fractions, and timing. |
| `zed_measure.py` | Record range measurements with explicit ground truth and capture settings. |
| `zed_detect_range.py` | Detection/range capture with CSV and optional annotated-video output. |
| `bench_stability.py`, `bench_retrieve.py`, `zed_sensor_diag.py` | Investigate capture stability, retrieval time, and sensor behavior. |
| `measure.py` and `clip.py` | PC-side SSH wrappers with spoken capture cues. |
| `analyze_measurements.py` | Produce measurement tables and error-versus-range plots from a measurement CSV. |

The Jetson requires a compatible ZED SDK/Python binding (`pyzed.sl`), camera setup, NumPy/OpenCV, and the detection model/runtime for detection experiments. The PC wrappers expect an SSH alias named `zedbox`, `spd-say`, and scripts deployed at particular paths in the Jetson home directory. Inspect those commands before using them. Model weights and exported detection engines must be supplied separately.

Suggested sequence:

1. Record the Jetson inventory and current SDK/camera configuration.
2. Run stereo/depth verification and inspect both the images **and** numerical valid-depth/timing results.
3. Check camera orientation explicitly: the verification script defaults to flip ON, while several later field-test tools default to OFF.
4. Collect repeated range measurements with an explicit reference distance and reference point. The measurement harness documents tape measurement from the left lens to the target; record any alternative datum.
5. Analyze the resulting CSV, including failed/invalid trials and capture settings in the experiment notes.

Example, on the Jetson with the camera and SDK ready:

```bash
python3 zedx_field_test/jetson/zed_verify.py --compare --out /tmp/zed-verification-new
```

Example, on the PC after copying a newly collected measurement CSV:

```bash
python3 more_ZED_files/analyze_measurements.py /path/to/measurements.csv
```

The plotting script contains focal-length/baseline constants from the original camera. Review them before using a different camera or calibration. Consult the [October 23 verification snapshot](zed_verify_20261023_195657/verify.json) as a historical baseline, not a target or acceptance threshold.

## Data and reproducibility

The root [`.gitignore`](.gitignore) keeps bags, logs, local settings, model/build outputs, and the large roadside recording out of Git. Keep raw data and generated model artifacts in the lab's agreed external storage; record their locations and hashes in experiment notes. Do not remove exclusions just to make a missing-input command work.

For each experiment, retain:

- **Code/environment:** Git commit, dependency versions, hardware, firmware/SDK, and relevant configuration.
- **Inputs:** recording/checkpoint identifiers, hashes where practical, and calibration/evaluation split.
- **Procedure:** exact commands, path changes, warm-up, frame count, and coordinate/time conventions.
- **Results:** measured values, units, failures, comparison baseline, and links to evidence.
- **Interpretation:** what the experiment establishes, what remains untested, and the next action.

In performance reports, distinguish a kernel measurement from full-system latency, simulator timing from hardware timing, and random-weight tests from trained-model evaluation. For power results, state the measured electrical boundary and whether idle power was subtracted.

## A useful first-week handoff

- [ ] Choose one workstream and read its latest notes.
- [ ] Locate missing recordings, models, and environment information with the lab.
- [ ] Reproduce one baseline and record any mismatch with the archive.
- [ ] Replace machine-specific paths for your setup without overwriting the archived evidence.
- [ ] Select one open issue and define a measurable success criterion.
- [ ] Leave a dated handoff with commands, results, remaining questions, and the next reproducible step.

When contributing, work on a branch, keep changes focused, and update the relevant project notes alongside the code. Preserve the upstream license files in `kr260-lidar-accel/third_party/`.
