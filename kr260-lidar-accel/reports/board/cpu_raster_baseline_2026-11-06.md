# KR260 CPU baseline: LiDAR -> BEV preprocessing (2026-11-06)

Exploratory runs (official = 0: boot firmware and measurement_protocol are not filled in yet).
Board: KR260 revB, 4x A53 @ 1.333 GHz (cpufreq userspace), Ubuntu 22.04.4, manifest v0.2.
Load average was ~0.6 before and after; someone else's PYNQ overlay was loaded in the PL but unused.
Input: 30,000 synthetic points per frame (placeholder until CARLA points/tick are confirmed),
16 distinct clouds cycled, 20 warmup + 300 measured frames, single thread.
Power: hwmon ina260_u14 = SOM 5 V input only (not the carrier, not the 12 V jack), sampled at 50 Hz,
5 s idle capture before each run. Idle ~3.16 W.

| Model | Pipeline | p50 ms | p99 ms | Stages (p50 ms) | Active W | Dynamic mJ/frame |
|---|---|---|---|---|---|---|
| InterFuser | upstream numpy (verbatim) | 40.44 | 41.83 | raster 40.39 | 3.64 | 19.7 |
| InterFuser | HLS kernel source on CPU, uint8 + float conversion | 6.95 | 7.17 | raster 4.35, to_float 2.52 | 3.51 | 2.4 |
| InterFuser | HLS kernel source on CPU, int8 NHWC (out_mode 1) | 4.14 | 4.24 | raster 4.11 | 3.39 | 1.0 |
| TransFuser 2022 | upstream numpy (verbatim) | 30.40 | 31.35 | raster 30.35 | 3.58 | 13.1 |
| TransFuser 2022 | HLS kernel source on CPU, uint8 + float conversion | 6.77 | 7.12 | raster 4.45, to_float 2.24 | 3.53 | 2.6 |
| TransFuser 2022 | HLS kernel source on CPU, int8 NHWC (out_mode 1) | 4.40 | 4.49 | raster 4.37 | 3.44 | 1.2 |

Notes
- Every C-kernel run first checked byte-equality with upstream (uint8) or float2fix(upstream) (int8).
- InterFuser's upstream path also does the float64 identity round-trip transform; TransFuser's doesn't.
- The int8 mode removes the 2.2-2.5 ms host conversion and makes the output directly usable as DPU input.
- These are the A53 software numbers the PL kernel has to beat. The PL number needs Vitis HLS + a bitstream.
- On the board: HLS C simulation 36/36 (csim and csim-fma), pytest 102 passed / 8 skipped (need reference
  dumps or torch, which only exist on the PC).

Raw records: results/runs/<run_id>/ and results/results.csv (copied back from ~/kr260-lidar-accel/results).
