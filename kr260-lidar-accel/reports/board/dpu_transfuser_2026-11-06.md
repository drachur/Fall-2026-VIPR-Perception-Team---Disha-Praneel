# TransFuser-2022 LiDAR branch on the KR260 DPU (2026-11-06)

Random weights + synthetic inputs: this verifies the deployment path, not driving accuracy.
GPT fusion transformers are NOT included (they run on the host and need torch, which the board lacks).

## Setup
- Same DPU overlay as InterFuser (pynq-dpu 2.5, loaded with board/load_dpu_overlay.sh).
- Models: build/vai_board/transfuser_2022/random_seed0/{tf_s1,tf_s2,tf_s3,tf_s4,tf_cc}/compiled/*.xmodel
  (vai_q 3.5 PTQ + vai_c_xir 3.5, fingerprint 0x0101000016010407). tf_s3.xmodel is 51 MB: RegNetY's
  grouped convs are stored and executed as dense convs.
- board/xgraph.py runs each stage: DPU subgraphs via VART, CPU subgraphs (fix2float -> sigmoid ->
  float2fix, DPU_ROUND) interpreted in numpy. Unknown op types raise.

## Correctness (4 held-out frames per stage, results/dpu_check_transfuser_random_seed0.json)
| Stage | DPU / CPU subgraphs | Values per frame | DPU vs quantizer sim | cosine vs float (min) |
|---|---|---|---|---|
| tf_s1 (stem + s1) | 3 / 3 | 294,912 | bit-exact 4/4 | 0.99809 |
| tf_s2 | 6 / 6 | 221,184 | bit-exact 4/4 | 0.99980 |
| tf_s3 | 14 / 14 | 147,456 | bit-exact 4/4 | 0.99988 |
| tf_s4 | 2 / 2 | 96,768 | bit-exact 4/4 | 0.99985 |
| tf_cc (1x1 1512->512) | 1 / 1 | 32,768 | bit-exact 4/4 | 0.99989 |
The CPU sigmoid path (our numpy fix2float/sigmoid/float2fix) is therefore also bit-exact.

## Latency (10 warmup + 100 measured frames, single thread)
Chain: raster (A53, int8, rot90) -> tf_s1 -> glue -> tf_s2 -> glue -> tf_s3 -> glue -> tf_s4 -> glue -> tf_cc.
glue = dequant NHWC->NCHW, 8x8 avg-pool (GPT input), bilinear upsample of a zero GPT stand-in, add, requant.

| Stage | p50 ms | of which DPU | of which CPU sigmoid |
|---|---|---|---|
| raster | 4.57 | | |
| tf_s1 | 9.26 | 7.17 | 1.99 |
| glue1 | 36.75 | | |
| tf_s2 | 17.03 | 13.97 | 2.94 |
| glue2 | 26.09 | | |
| tf_s3 | 50.00 | 43.75 | 6.02 |
| glue3 | 16.55 | | |
| tf_s4 | 14.33 | 13.21 | 1.06 |
| glue4 | 13.14 | | |
| tf_cc | 0.98 | 0.68 | 0.24 |
| end to end (no GPT) | 189.3 (p99 191.2) | 78.8 total | 12.3 total |

Power (ina260_u14, SOM only): idle 4.30 W, active 5.04 W, 954 mJ/frame total, 139 mJ/frame above idle.

## What this means
1. DPU time 78.8 ms for 34.4 GOP (0.44 TOPS). tf_s3 alone is 43.8 ms: the grouped-conv dense expansion
   (24.5 GOP compiled vs 5.4 GOP in the model) is the single largest DPU cost. InterFuser's whole LiDAR
   branch takes 6.9 ms on the same DPU.
2. The 21 DPU<->CPU sigmoid round-trips cost 12.3 ms per frame in Python. A C++ graph runner would cut
   this; a hard-sigmoid fine-tune would remove it (model change, team decision).
3. The host fusion glue (92.5 ms) is the biggest item and the easiest to fix: it is first-version scalar
   C with layout transposes and a double-precision requantize per element. Keeping the residual path in
   NHWC, fusing dequant+add+requant, and NEON would bring it down by a large factor.
4. Still missing for a full TransFuser LiDAR branch: the four GPT transformers on the A53.

## Update 2026-11-12: host-side optimization
Changes (all bit-identical to the previous path; DPU check rerun: 5 stages x 4 frames, max 0 LSB):
- host/glue.cpp: glue_fuse_residual_nhwc (dequant + bilinear-upsampled GPT output + add + requant in
  one NHWC pass, exact round-half-up without the float "+0.5" trap) and glue_pool_anchors_nhwc
  (8x8 GPT anchors pooled from int8 in int32). Built -O3 -fno-trapping-math so the channel loops vectorize.
- board/xgraph.py: fix2float -> sigmoid -> float2fix CPU subgraphs replaced by a 256-entry int8 table
  built with the same numpy math (proved equal for every int8 input, tests/test_xgraph_lut.py);
  DPU output buffers reused across runs.

Back-to-back on the board (10 warmup + 100 measured, same day, same overlay):

| | old: --glue ref --no-lut | new: fused glue + sigmoid LUT |
|---|---|---|
| end to end p50 (no GPT) | 181.9 ms | 104.9 ms |
| fusion glue (4 steps) | 85.3 ms | 17.0 ms |
| CPU sigmoid steps (21) | 12.5 ms | 4.9 ms |
| DPU (5 stages) | 78.4 ms | 77.4 ms |
| raster | 4.6 ms | 4.6 ms |
| power active / above idle per frame | 5.04 W / 135 mJ | 5.28 W / 103 mJ |

The DPU is now ~74% of the frame, and tf_s3 alone (43 ms) is the grouped-conv dense expansion.
Remaining host time is mostly Python overhead between the 26 DPU calls; a C++ VART runner removes it.
Records: results/runs/20261112T172448624859Z_transfuser_2022_dpu_lidar_branch_ref_ops,
         results/runs/20261112T172516418101Z_transfuser_2022_dpu_lidar_branch_fused_lut.

## Update 2026-11-12 (later): C++ graph runner + unused-step elimination
- board/cpp/xgraph_runner.cpp -> libxgraph.so (built on the board against VART 2.5 RunnerExt, runner-owned
  zero-copy buffers), C ABI wrapped by board/xgraph_cpp.py; run_dpu_transfuser.py --runner cpp|py.
  Its sigmoid tables (std::exp) are identical to the numpy tables for all 126 fix-point pairs tested.
- Both runners now drop CPU subgraphs whose outputs nothing uses: each stage ended with a fix2float
  of the whole output map (up to 295k values) that the pipeline never read.
- DPU check: both runners bit-exact, 5 stages x 4 frames, 0 LSB.

| | py runner, before | py runner, unused step dropped | C++ runner |
|---|---|---|---|
| end to end p50 (no GPT) | 105.2 ms | 101.6 ms | 94.3 ms |
| DPU (5 stages, incl. buffer copies) | 77.6 ms | 77.4 ms | 70.7 ms |
| CPU sigmoid steps | 5.0 ms | 1.4 ms | 0.12 ms |
| fusion glue | 17.1 ms | 17.1 ms | 17.1 ms |
| power above idle per frame | 105 mJ | 101 mJ | 94 mJ |

A first C++ version without the zero-copy outputs and with the unused step still in was no faster
than Python (105.7 ms): Python overhead around the DPU calls was never the main cost.
Today's progression for the TransFuser LiDAR branch (no GPT): 181.9 -> 104.9 -> 101.6 -> 94.3 ms.
The DPU is now 75% of the frame; tf_s3's 40 ms is the grouped-conv dense expansion.

## Update 2026-11-12 (evening): grouped convolutions split per group
tools/quantize_compile.py --group-split rewrites each grouped 3x3 ConvNormAct (21 of them, groups
3/9/24/63) as G branches conv -> BN slice -> ReLU, then concat. Same function (float output identical
to upstream, rel L2 0.0); BN and ReLU moved before the concat so the ReLU stays fused on the DPU
(a ReLU after the concat went to the CPU, +13 crossings in s3). Partition unchanged (3/6/14/2/1).

| Stage | compiled GOP before -> after | DPU ms before -> after |
|---|---|---|
| tf_s1 | 1.01 -> 0.50 | 5.9 -> 5.4 |
| tf_s2 | 5.33 -> 1.51 | 11.8 -> 8.7 |
| tf_s3 | 24.46 -> 5.41 | 39.7 -> 26.8 |
| tf_s4 | 3.49 -> 0.89 | 12.7 -> 4.2 |
| tf_cc | 0.10 -> 0.10 | 0.5 -> 0.5 |
| total | 34.4 -> 8.3 | 70.6 -> 45.6 |

DPU check: bit-exact vs quantizer sim (5 stages x 4 frames). End to end (C++ runner, fused glue):
94.2 -> 69.2 ms/frame; 94 -> 71 mJ/frame above idle. tf_s3's 4.5x smaller workload gives 1.5x less
time: 24-channel convs use the B4096 array poorly, but the split is a clear net win.
Models: build/vai_board_gsplit/transfuser_2022/random_seed0/. tf_s3.xmodel shrinks 51 -> 19 MB.
