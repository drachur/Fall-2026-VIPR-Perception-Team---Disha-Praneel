# Trained TransFuser stem (seed 1): real quantization error, improved config, outlier and split cost (2026-11-19)

Scope: the trained three-channel LiDAR stem (tf_s1) deployed in Disha's closed-loop runs, built by the
other workspace as build/trained_tp/transfuser_2022/w_71520f0f6d89 (xmodel sha256 9f66f6eb...).
Weights: model_seed1_39.pth (sha256 71520f0f...). Data: the 917 + 917 inputs saved at inference ticks
in TransFuser-diagnostic-pair-dusqg9 (reference/ and board/policy-inputs), read-only.

## 1. The reported stem error was dominated by frames the model never sees
The earlier check (8 consecutive recorded ticks) alternated between ~20 and ~6,200 occupied BEV cells.
CARLA's LiDAR spins at 10 Hz while the simulation ticks at 20 Hz, so each tick holds half a sweep; every
other tick is the back half, outside TransFuser's forward BEV window. Upstream TransFuser only runs the
network every other tick (config.action_repeat = 2, "because the LiDAR operates at half the frame rate
of the simulation"). All 1,834 saved inference inputs are dense: min 3,321, median ~6,050 occupied cells.
The 12-89 % / cosine 0.595 figures therefore come from inputs that do not occur in deployment.

## 2. Real error of the deployed stem (200 held-out board-run inference inputs, vs FP32)
relative L2 median 12.1 %, p95 17.5 %, max 24.1 %; worst cosine 0.975. Over all 917 board-run inputs:
median 11.9 %, max 24.1 %. Rounding the FP32 output to the deployed 0.25 output step alone gives
6.9 % (median): about half of the error is the int8 output grid.

## 3. What helps and what does not (all scored on the same 200 held-out board-run inputs)
| Config | rel L2 median | p95 | max | worst cosine |
|---|---|---|---|---|
| deployed (calibrated on 32 consecutive ticks, half near-empty) | 12.1 % | 17.5 % | 24.1 % | 0.975 |
| recalibrated on 32 dense inference inputs (reference run) | 49.6 % | 105 % | 155 % | 0.603 |
| recalibrated on 128 dense inference inputs | 41.0 % | 78 % | 115 % | 0.699 |
| **fix-point search from deployed, input fp kept at 6 (candidate)** | **10.65 %** | **16.3 %** | **23.3 %** | 0.975 |
| same, output fix point 2 -> 3 | 23.2 % | 31.9 % | 36.3 % | 0.943 |
- Plain recalibration on dense frames picks coarser activation scales on 11 of 21 nodes (larger peaks),
  and the extra rounding outweighs the clipping it avoids. More calibration data alone is not the fix.
- tools/stem_fixpos_search.py: greedy +/-1 moves of activation fix points, objective = mean rel L2 on 48
  reference-run inputs, accepted 9 moves (11.96 % -> 10.62 % on calibration frames). The input-node move
  (6 -> 7, no gain, would saturate 1.0 and break the input contract) was reverted. Held-out gain matches
  calibration gain (no overfitting). Lower error on 853 of 917 board-run frames (median -10.7 %).
- Output fix point 3 is much worse: stem outputs often exceed 15.9, so clipping dominates. Fix point 2 is
  right; its 6.9 % rounding floor is inherent to int8 with one power-of-two scale per tensor.

## 4. Candidate build, checked on the KR260
build/stem_study/searched_in6/compiled/tf_s1.xmodel, sha256 9aed58dbf42b1dd46ba058408587fc1a0e6882a719831df0444ec7d65d7a7fca
- Same contract as the deployed stem: input (1,256,256,3) fix point 6, output (1,64,64,72) fix point 2;
  3 DPU / 3 CPU subgraphs; 0.511 GOP.
- Board: bit-exact vs quantizer simulation (0 LSB, board/check_bench_xmodel.py); 5.62 ms p50, 5.83 ms p99
  (C++ runner, 200 frames); 8.0 mJ/frame above idle (SOM sensor).
  Record: results/runs/20261119T174459757368Z_transfuser_2022_tf_s1_trained_searched_cpp
- Copy on the board: ~/kr260-lidar-accel/build/stem_study/searched_in6/ (the deployed model is untouched).

## 5. The 53 cm waypoint outlier (step_005718, t = 285.95 s)
tools/stem_error_per_frame.py computed the stem feature error for all 917 board-run inference inputs
(quantizer simulation = board output, bit-exact) and it was joined with the shadow waypoint deltas from
board/diagnostics.jsonl (build/stem_study/stem_error_vs_waypoints_board_run.json):
- the stem error at the outlier frame is ordinary: 11.75 %, rank 487 of 917 (median);
- stem error does not predict waypoint deltas: Spearman -0.29; frames with delta > 10 cm (28) have median
  stem error 11.6 % vs 12.0 % for the rest;
- the six largest deltas (37-53 cm) all fall in one ~10 s window (286-295 s, dense traffic queue), and a
  differing detection count makes a > 10 cm delta 6x more likely (13 % vs 2.1 %).
Interpretation: the stem quantization error is the only input difference, but it is not unusual there;
the policy (detection head + waypoint decoder) is much more sensitive in that scene. The candidate lowers
the stem error on those six frames by ~15 % (e.g. 11.75 % -> 10.03 %); whether that shrinks the waypoint
deltas needs Disha's full-policy replay.

## 6. Cost of the split deployment (host <-> board over SSH)
tools/time_split_roundtrip.py, 200 real inputs, persistent SSH session like the agent (results/split_roundtrip.json):
| Path | p50 | p99 |
|---|---|---|
| SSH transport only (196,608 B in, 294,912 B out, no DPU) | 6.73 ms | 7.58 ms |
| Disha's worker (transport + DPU stem, deployed model) | 13.09 ms | 13.89 ms |
About half of the board stage is moving bytes over SSH (~73 MB/s effective). The same stem in FP32 on the
host GPU would take well under 1 ms, so in this split the board adds latency; that is expected for a
stem-only offload and must be stated in the joint latency write-up. Options: plain TCP instead of SSH
(no encryption on the A53), sending XYZI and rastering on the board, or offloading more than the stem.

## For Disha: closed-loop A/B with the candidate
1. In board/seed1_stem_worker.py the model path and SHA-256 are pinned. For the B arm, point it at
   build/stem_study/searched_in6/compiled/tf_s1.xmodel and digest 9aed58db...7fca (contract unchanged:
   input fp 6, output fp 2, shapes identical; no host-side change needed).
2. Keep everything else identical to the diagnostic pair (route 16, seed 1, Epic/Vulkan, same wrapper).
3. Compare the shadow waypoint deltas (mean, p95, max, frames > 10 cm) and the 285-295 s window first;
   driving scores from one route are not enough to rank the two stems.
