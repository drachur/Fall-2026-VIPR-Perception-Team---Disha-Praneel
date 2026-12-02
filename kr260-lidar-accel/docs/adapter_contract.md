# LiDAR→BEV adapter contract (v0.1, draft for Disha review)

The reusable accelerator consumes a point cloud plus one adapter config and produces the exact
LiDAR tensor a model was trained on. Each model gets one YAML in `configs/adapters/`; the
hardware bitstream stays the same. Everything below is checked by `tests/test_golden.py`
against verbatim copies of the upstream code.

## Fields

| Group | Field | TransFuser 2022 | InterFuser | Notes |
|---|---|---|---|---|
| input | point fields / dtype | x,y,z float32 | x,y,z float32 | intensity dropped by both |
| input | sensor mount | (1.3, 0, 2.5), yaw −90° | same | CARLA `sensor.lidar.ray_cast` |
| timing | update cadence | every tick | every 2nd tick (`step % 2 == 0` or `step < 4`) | host-side hold, not hardware |
| pre | y negation | yes | yes | |
| pre | rigid 2-D transform | none | identity round-trip (`transform_2d_points(r,t,r,t)`) | hardware skips it, see deviations |
| raster | x range / bins | [−16, 16] / 256 (0.125 m) | [−28, 29] / 224 (**0.2545 m**) | InterFuser's `+1` in `linspace` is preserved, not "fixed" |
| raster | y range / bins | [−32, 0] / 256 (0.125 m) | [−28, 0] / 224 (0.125 m) | |
| raster | binning rule | `np.histogramdd` | same | `[e_k, e_k+1)`, last bin closed, out-of-range dropped |
| raster | height threshold | z ≤ −2.3 → below | z ≤ −2.0 → below | |
| raster | threshold precision | **float32** | float64 | changes the result for z = −2.2999999523 |
| raster | count clip / scale | 5 / 0.2 | 5 / 0.2 | |
| output | channels | [above, below] | [below, above, sum] | sum = clip(below)+clip(above) |
| output | spatial transform | `rot90` clockwise | none | hardware does it as addressing: `out[c,i,j] = hist[c, H−1−j, i]` |
| output | shape | 2×256×256 | 3×224×224 | |
| output | extra channels | target-point image (**VERIFY** in checkpoint `args.txt`) | none | drawn on host |
| downstream | LiDAR CNN | RegNetY-032 (**VERIFY**), fused with image at 4 scales | ResNet18-D → 1×1 proj → mean, one contiguous subgraph | |
| quant | input scale, calibration split, weights hash | TBD after calibration | TBD | filled into YAML + run manifest |

## Hardware/host boundary

The FPGA kernel writes **uint8 clipped counts** in model channel order and layout
(`golden.bev_raster.to_hw_counts`). Converting to the model's float tensor is `count / 5`. For the
DPU, the INT8 input needs `round(count/5 · 2^fix_pos)`. 0.2 is not a power of two, so this step
introduces input quantization error. The error is known in advance and has to be reported.

Binning in hardware uses float32 only: `idx = floor((v − e0)·inv_w)`, then one ±1 correction
against a table of edges **rounded up to float32** (`ceil_to_f32`). Because the points are float32,
`v ≥ ceil32(edge64)` is the same test as numpy's float64 `v ≥ edge64`. That makes the result
bit-exact with no float64 hardware (tested on random, dense and on-edge ±1-ulp points).

## Known deviations (documented, not hidden)

1. **InterFuser identity round-trip skipped in hardware.** Upstream multiplies by a pose matrix
   and its inverse in float64. A point lying *exactly* on a bin edge can then move by ~1e-15 m and
   change bin, depending on GPS pose. Measured: 0 changed cells on 5 synthetic clouds × 3 poses;
   4–128 of 2,704 deliberately on-edge points. Real CARLA clips must report this count in the
   equivalence check.
2. **INT8 input quantization** of {0, 0.2, …, 2.0}, as above.

## Open items to confirm with Disha

- [ ] TransFuser checkpoint `args.txt`: `use_target_point_image`, `image/lidar_architecture`, `n_layer`.
- [ ] CARLA LiDAR `rotation_frequency` / points per tick in each original leaderboard config (timing field).
- [ ] Point dtype reaching `prepare_lidar()` is float32 in the original environment (sets threshold precision).
- [ ] Waypoint counts for each `pred_wp` boundary tensor.
- [ ] Fixed equivalence clips (IDs + hashes) for the run manifest.
