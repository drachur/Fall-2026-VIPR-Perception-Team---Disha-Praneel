# Support matrix (v0.3)

Status key: **planned** (from code reading), **golden** (Python model bit-exact with upstream),
**csim** (HLS C simulation byte-exact with upstream), **compiled** (vai_q PTQ + vai_c_xir xmodel built, random weights), **host-tested** (host/glue.cpp matches upstream torch), **board** (ran on the KR260 DPU, bit-exact vs quantizer sim), **inspected** (Vitis AI 3.5 inspector, generic
`DPUCZDX8G_ISA1_B4096`, random weights; RERUN with the board's `arch.json`), **board**, **policy**.

| Stage | TransFuser 2022 | InterFuser | Target | Status |
|---|---|---|---|---|
| Point load + y negation | ✓ | ✓ | HLS `bev_raster` | csim |
| Identity round-trip transform | — | ✓ (skipped) | removed; deviation documented | golden |
| BEV histogram (bins, threshold, clip, channels, layout) | 2×256×256 | 3×224×224 | HLS `bev_raster`, one source, config blob per model | csim (16/16 cases byte-exact) |
| Target-point image channel | VERIFY | — | ARM host | planned |
| LiDAR CNN backbone convs/BN/ReLU/residual | RegNetY-032 | ResNet18-D | DPU | **board**, bit-exact (InterFuser 6.9 ms; TransFuser 45.6 ms DPU with grouped-conv split) |
| SE block global mean (×21) | `x.mean((2,3))` | — | **CPU as written**; DPU after float-equivalent rewrite to `adaptive_avg_pool2d(1)` | inspected |
| SE block sigmoid gate (×21) | ✓ | — | **CPU** (board/xgraph.py, exact int8 LUT; DPUCZDX8G has no sigmoid) | board, bit-exact (4.9 ms/frame total) |
| AdaptiveAvgPool → 8×8 anchors | ✓ | — | DPU | inspected |
| Bilinear upsample (fusion glue) | ✓ | — | **CPU** (host/glue.cpp, fused NHWC) | board: 17.0 ms/frame total glue (was 85 ms) |
| Residual add after fusion | ✓ | — | DPU | inspected |
| 1×1 proj 512→256 | — | ✓ | DPU | board |
| BEV counts → DPU int8 input (NHWC) | ✓ | ✓ | HLS `bev_raster` out_mode 1 (16-entry LUT in the config blob); host/glue.cpp LUT as fallback | csim (36/36 cases incl. fix_point 4/6/7) |
| Spatial mean of LiDAR tokens | — | ✓ | CPU (host/glue.cpp) | host-tested |
| GPT fusion transformers ×4 | ✓ | — | ARM host (ONNX Runtime) | board: fp32 ~5.3 s/frame, int8 ~3.1 s (GPT4 220M params) |
| Image branch | RegNetY-032 | ResNet50-D | DPU | board, bit-exact: InterFuser 57.7 ms (4 views); TransFuser 84.0 ms (grouped-conv split) |
| Transformer encoder/decoder, heads, GRU waypoints | ✓ | ✓ | ARM host (ONNX Runtime) | InterFuser board: fp32 947 ms, int8 729 ms/frame; TransFuser: GPTs above |
| PointPillars, sparse conv | not supported | — | out of scope | — |

## DPU partition (inspector, `reports/inspector/summary.md`)

| LiDAR branch | DPU ops | CPU ops | DPU↔CPU crossings |
|---|---|---|---|
| InterFuser ResNet18-D + proj | 54 | 2 | 1 |
| TransFuser RegNetY-032, as written | 238 | 84 | 84 |
| TransFuser, SE mean → avg-pool (float-equivalent) | 259 | 21 (sigmoid on C×1×1) | 42 |
| TransFuser, + hard-sigmoid (**changes model**, needs fine-tune + re-eval) | 280 | 0 | 0 |

Deployment plan: the float-equivalent avg-pool rewrite. The 21 sigmoid round-trips must be timed
on the board. If they dominate, a hard-sigmoid fine-tune becomes a team decision with Disha: it is
a model change and needs its own accuracy and CARLA evaluation. In addition, TransFuser's 4 fusion
points add CPU work: the GPT blocks and bilinear upsampling.

## Compile results (reports/compile/summary.md, random weights, generic B4096 arch)

| Subgraph | DPU subgraphs | DPU workload GOP | Float model GOP |
|---|---|---|---|
| InterFuser LiDAR (ResNet18-D + proj) | 1 | 4.13 | 4.12 |
| TransFuser stem+s1 / s2 / s3 / s4 / cc | 3 / 6 / 14 / 2 / 1 | 1.01 / 5.33 / 24.46 / 3.49 / 0.10 | 0.50 / 1.50 / 5.40 / 0.89 / 0.10 |

The DPU compiler turns RegNetY's grouped 3×3 convs into dense ones, so TransFuser's DPU workload is about 4× the
model's. The BEV input fix_point is 6, so InterFuser's `sum` channel saturates at count 10.
