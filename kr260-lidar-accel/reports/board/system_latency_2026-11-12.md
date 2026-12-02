# System latency picture on the KR260 (2026-11-12)

> **CORRECTION 2026-11-19 (InterFuser camera sizes).** The InterFuser numbers below were measured with the
> left and right cameras at 224x224. interfuser_agent.py feeds them at **128x128** (create_carla_rgb_transform(128));
> only the front view is 224x224, and the center view is 128x128. Corrected measurements (random weights,
> same scripts, results/runs/20261119T175*):
> | Part | as reported below (wrong) | corrected |
> |---|---|---|
> | InterFuser camera DPU per frame | 57.7 ms (3 x 224 + 128) | **40.7 ms** (224 + 3 x 128) |
> | InterFuser perception frame, sequential / overlapped | 69.6 / 65.9 ms | **52.3 / 48.6 ms** |
> | InterFuser transformer + heads, fp32 / int8 (4 threads) | 947 / 729 ms | **827 / 638 ms** (151 encoder tokens, not 217) |
> | InterFuser pipelined frame rate | 1.04 fps | **1.19 fps** (838 ms period) |
> The conclusions (transformer dominates; ~1 fps fully on the board) are unchanged. TransFuser numbers are unaffected.
> Trained-weight InterFuser results: reports/board/interfuser_trained_2026-11-19.md.

Everything below is measured on the board (single frame, batch 1), random weights, synthetic inputs.
Both camera branches are measured on the DPU (InterFuser 13:20, TransFuser 13:29), and both models' perception frames are measured as one pipeline.

## Per-frame cost by part

| Part | Where | InterFuser | TransFuser 2022 |
|---|---|---|---|
| LiDAR -> BEV raster | A53 (C kernel code; FPGA kernel later) | 4.2 ms | 4.6 ms |
| LiDAR CNN branch | DPU (B4096) | 6.9 ms | 45.6 ms (grouped-conv split; 70.6 before) |
| Host glue between DPU stages | A53 (host/glue.cpp, C++ runner) | 0.3 ms (token mean) | 17.1 ms glue + 0.1 ms sigmoids |
| LiDAR side, end to end | | 11.4 ms | 69.2 ms |
| Camera CNN branch | DPU (B4096) | 57.7 ms (ResNet50-D + proj: 3 x 16.6 ms at 224x224 + 8.0 ms at 128x128; bit-exact) | 84.0 ms (RegNetY-032, 160x704, grouped-conv split; 5 stages, bit-exact) |
| Perception on the DPU side, total | | 65.9 ms measured as one pipeline | 150.7 ms as one pipeline, branches in 2 threads (185.0 sequential; GPT excluded) |
| Transformer(s) + heads, fp32 | A53, ONNX Runtime 1.16.3, 4 threads | 947 ms (encoder 6 + decoder 6 + GRU + heads) | ~4.1-5.5 s for the 4 GPTs (GPT1 96, GPT2 224, GPT3 828 ms, GPT4 est.) |

ONNX Runtime outputs match PyTorch (rel L2 < 1e-6) for every exported model.
Power while the A53 runs the transformer: ~5.5-5.6 W (SOM), vs 4.3 W idle with the DPU loaded.

## What it means
1. The accelerated LiDAR front end is no longer the bottleneck for either model.
2. The transformers on the A53 in fp32 are: InterFuser ~1 s/frame, TransFuser ~5 s/frame. Neither
   is real time. TransFuser's GPT4 alone has 220M parameters (n_embd 1512, 8 layers, 174 tokens).
3. Options for the team (none applied; all change the deployment or the numerics):
   - keep the transformer on the PC/GPU host and send LiDAR tokens from the KR260 (system split);
   - int8/fp16 transformer on the A53 (ONNX Runtime quantization; needs accuracy re-evaluation);
   - a transformer-capable accelerator in the PL (out of scope for DPUCZDX8G);
   - prioritise InterFuser (5x cheaper transformer, 6x cheaper LiDAR CNN).

InterFuser per frame, everything measured: ~69 ms perception (DPU + A53 raster) + 947 ms transformer
(fp32; 729 ms int8) = ~1.0 s; the transformer is ~93% of the frame. Camera compile: 8.73 GOP per
224x224 view, 2.85 GOP for the center view (29.0 GOP/frame, 7x the LiDAR branch), one DPU subgraph each.

## Records
- InterFuser front end: results/runs/*_interfuser_dpu_frontend_{py,cpp} (11.41 / 11.46 ms)
- InterFuser transformer: results/runs/*_interfuser_head_onnx_t4 (947 ms), *_t1 (3292 ms)
- InterFuser cameras: results/runs/20261112T181907902312Z_interfuser_if_rgb_cpp, 20261112T181917041100Z_interfuser_if_rgb_center_cpp
- TransFuser GPTs: results/runs/*_gpt_onnx_t4 (gpt_estimate.json)
- TransFuser LiDAR branch split vs original: results/runs/20261112T180306078032Z_* vs 20261112T180241042253Z_*

## int8 transformers on the A53 (exploratory; changes the numerics)
tools/quantize_onnx_int8.py: ONNX Runtime 1.16.3 pre-processing + dynamic int8 quantization (int8 weights,
activations quantized at run time). Quantized on the PC in a private venv (onnx 1.15, numpy < 2); the
.onnx files are platform-independent. Timed on the board with the same scripts (--suffix _int8), 4 threads.

| Model | fp32 | int8 dynamic | int8 vs fp32 PyTorch (random weights, 1 frame) |
|---|---|---|---|
| InterFuser encoder+decoder+GRU+heads | 947 ms | 729 ms | traffic cos 0.989, waypoints cos 0.68, small heads ~noise |
| TransFuser GPT1 | 96 ms | 109 ms | cos 0.9997 |
| TransFuser GPT2 | 224 ms | 199 ms | cos 0.9998 |
| TransFuser GPT3 | 828 ms | 589 ms | cos 0.9997 |
| TransFuser GPT4 (8 layers, estimated) | ~4.1 s (bound 5.5) | ~2.2 s (bound 3.7) | 1 layer: cos 0.9998 |
| TransFuser all four GPTs | ~5.3 s | ~3.1 s | |

- int8 gives only 1.3-1.8x on the A53 (ARMv8.0: no int8 dot-product instructions). Neither model gets
  near real time on the A53, fp32 or int8.
- InterFuser's int8 head deviates strongly from fp32 even on this one random-weight frame (waypoints
  cos 0.68). That must be checked with real weights before int8 is considered for InterFuser.
- Model sizes: GPT3 128 -> 32 MB, GPT4 (full, by scaling) ~880 -> ~220 MB, InterFuser head 12.6 -> 4.7 MB.
Records: results/runs/*_head_onnx_int8_t4, *_gpt_onnx_int8_t4 (gpt_estimate.json).

## Where the transformer time goes (ONNX Runtime profiler on the A53, fp32, 4 threads, 10 runs)
board/profile_onnx.py; raw summaries in results/profiles/.

InterFuser encoder + decoder + heads (955 ms per run):
- decoder (6 layers, 411 queries: 400 traffic-map + 11) >= 474 ms (~50%)
- encoder (6 layers, 217 tokens) >= 230 ms (~25%)
- ~25% sits in ONNX Runtime-fused GELU / transpose-matmul nodes that lost their layer names; they are the
  feed-forward parts of the same encoder/decoder layers
- prediction heads + GRU waypoints < 1%
- by op: MatMul 62%, FusedMatMul 14%, BiasGelu 9%, Softmax 5%, Gemm 5%

TransFuser GPT3 (767 ms per run): MatMul 90%, LayerNorm 2%, Softmax 0.5%. With 174 tokens the attention
itself is cheap; the cost is the large weight matrices (n_embd 576; GPT4 has 1512).

=> In both models the transformer cost is dense matrix multiplication, i.e. the most accelerable kind of
work (GPU, or a matmul engine in the PL). InterFuser's 400 traffic-map queries make the decoder the
biggest single part.

## InterFuser perception frame as one pipeline (board/interfuser_frame.py, 100 frames)
raster (A53) + LiDAR DPU + 3 camera views (224) + center view (128) on the DPU + host LiDAR token:
- sequential: 69.6 ms p50 (raster 4.3, cameras 58.0, LiDAR DPU 6.9, token 0.3); 6.57 W active
- raster in a second thread, overlapped with the camera DPU runs: 65.9 ms p50 (raster fully hidden,
  0.06 ms wait); 6.75 W active. ~15 frames/s for the perception side.
The camera DPU runs are 88% of the perception time.
Records: results/runs/20261112T182413866624Z_interfuser_perception_seq, 20261112T182430402233Z_interfuser_perception_overlap

## InterFuser transformer thread scaling (A53, fp32)
1 thread 3292 ms, 2 threads 1675 ms (2.0x), 3 threads 1189 ms (2.8x), 4 threads 947 ms (3.5x).
Near-linear: the four A53 cores are used well; there is no headroom left on the CPU side.

## TransFuser image branch on the DPU (13:27-13:29)
tools/quantize_compile.py --group-split --only tf_img_s1 ... tf_img_cc (build/vai_board_img/); checked and
timed per stage with board/check_bench_xmodel.py (C++ runner, incl. CPU sigmoid steps), 50 runs each.
| Stage | GOP | DPU + sigmoid p50 | check |
|---|---|---|---|
| tf_img_s1 (stem + s1) | 0.88 | 10.8 ms | bit-exact, cos 0.9997 |
| tf_img_s2 | 2.59 | 16.2 ms | bit-exact, cos 0.9998 |
| tf_img_s3 | 9.30 | 48.8 ms | bit-exact, cos 0.9999 |
| tf_img_s4 | 1.54 | 7.6 ms | bit-exact, cos 0.9998 |
| tf_img_cc | 0.17 | 0.7 ms | bit-exact, cos 0.9999 |
| total | 14.5 | 84.0 ms | |

## TransFuser perception frame as one pipeline (board/transfuser_frame.py, 50 frames, 13:31)
Both branches, all 5 stages each (grouped-conv split, C++ runner), fused glue for both (LiDAR 8x8 and image
5x22 GPT anchors; GPT outputs are zero stand-ins):
- 185.0 ms p50 (p99 186.4): raster 4.5, LiDAR DPU 48.3, image DPU 85.3, LiDAR glue 17.2, image glue 28.9 ms
- 5.51 W active, 222 mJ/frame above idle. ~5.4 frames/s for perception; the GPTs add ~3-5 s on the A53.
Record: results/runs/20261112T183105952433Z_transfuser_2022_perception_both_branches
- With --parallel (LiDAR and image branch in two threads, joined at every GPT fusion point): 150.7 ms p50
  (p99 151.8), 5.79 W active. The DPU still runs one job at a time, but each branch's CPU work (sigmoid
  steps, pooling, glue) overlaps with the other branch's DPU work. board/verify_transfuser_parallel.py:
  final tensors and all GPT anchors identical to the sequential schedule on 4 frames.
  Record: results/runs/20261112T183231917892Z_transfuser_2022_perception_both_branches_parallel

## InterFuser fully on the board, pipelined (board/interfuser_pipelined.py, 13:35)
Frame n's transformer (A53, 4 threads, fp32) runs while frame n+1's perception (DPU + raster) runs in a
second thread, in lockstep (one perception run per transformer run):
- alone: perception 69.1 ms, transformer 908 ms
- lockstep: perception 84.0 ms, transformer 958 ms (+5.5%), frame period 959 ms -> 1.04 frames/s;
  latency per frame ~1.04 s. Perception is fully hidden behind the transformer.
- stress test (perception looping continuously, ~30 runs per transformer run): transformer slows to
  ~2.34 s (2.6x). Likely DDR bandwidth contention between the DPU and the A53 matmuls; a design that keeps
  the DPU busy all the time must account for it.
Output: results/interfuser_pipelined_t4.txt
