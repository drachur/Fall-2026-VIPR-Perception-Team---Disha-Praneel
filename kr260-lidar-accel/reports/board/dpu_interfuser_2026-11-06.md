# InterFuser LiDAR front-end on the KR260 DPU (2026-11-06)

First run of our compiled model on the board's DPU. Random weights + synthetic point clouds:
this verifies the deployment path bit-exactly; it says nothing about driving accuracy.

## Setup
- DPU: PYNQ pynq-dpu 2.5 overlay (DPUCZDX8G, B4096), xclbin UUID 08e01005-a296-7ca9-9dcf-551f9c5fde2b,
  CU at 0x80010000, loaded with `sudo bash board/load_dpu_overlay.sh` (unloads the dfx-mgr base design first).
- Model: build/vai_board/interfuser/random_seed0/if_lidar/compiled/if_lidar.xmodel
  (vai_q_pytorch 3.5 PTQ + vai_c_xir 3.5, fingerprint 0x0101000016010407), run with VART 2.5 python.
- Pipeline (board/run_dpu_interfuser.py): HLS raster kernel source on the A53, int8 NHWC mode, writing
  straight into the DPU input buffer -> DPU (ResNet18-D + 1x1 proj) -> host dequant + spatial mean
  (host/glue.cpp) = InterFuser's global LiDAR token.

## Correctness (4 held-out frames, results/dpu_check_interfuser_random_seed0.json)
| Check | Result |
|---|---|
| Raster int8 output vs float2fix(upstream float BEV, fix_point 6) | exact, 4/4 frames |
| DPU output vs vai_q quantizer simulation of the same xmodel | bit-exact, 12,544/12,544 values per frame, 4/4 frames |
| DPU output vs float model | cosine 0.9995–0.9999, rel L2 0.016–0.031 |
| Host global token vs float model | rel L2 0.009–0.011 |

## Latency and power (20 warmup + 300 measured frames, single thread, 30k synthetic points)
| Stage | p50 ms | p99 ms |
|---|---|---|
| raster (A53, int8 NHWC) | 4.145 | 4.311 |
| dpu_lidar (VART execute_async + wait) | 6.905 | 6.995 |
| host_token (dequant + mean) | 0.359 | 0.422 |
| end to end | 11.476 | 11.730 |

- 87 frames/s sequential. DPU throughput: 4.13 GOP / 6.9 ms = 0.60 TOPS. That is ~49% of the B4096 peak
  if the DPU clock is 300 MHz (not verified on this overlay).
- Power (ina260_u14, SOM 5 V input only): idle 4.31 W with the DPU overlay loaded (3.16 W with the
  base design), active 5.65 W, 65.0 mJ/frame total, 15.4 mJ/frame above idle.
- For comparison, the upstream numpy preprocessing alone takes 40.4 ms on the A53
  (reports/board/cpu_raster_baseline_2026-11-06.md).

## The crash on the first attempt
The first try hard-locked the board (journal ended abruptly; power-cycle needed). At boot, dfx-mgr loads
the k26-starter-kits base design (no DPU) and XRT had no xclbin registered, so creating the VART runner
made XRT load dpu.xclbin under the live base design. Fix: unload the dfx-mgr app and load the DPU through
PYNQ first (board/load_dpu_overlay.sh, root, after every reboot). Afterwards the kernel logs
"The XCLBIN already loaded" when VART starts, and no reprogramming happens. Files copied just before the
crash were lost (unclean shutdown): always `sync` after copying to the board.
